from __future__ import annotations

import argparse
import ctypes
import os
import platform
import resource
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from scripts import decode_d49_native as tiles
from scripts import decode_d50_graph as audit
from scripts import decode_d50_seal as seal
from scripts.build_synthesis_cpu import HEADERS, model_class, stage_headers
from scripts.reasoning_audio_repair.common import ROOT, encoded, require, sha, write_once
from scripts.synthesis_fast.bundle import transform


class Meter(tiles.Meter):
    def __init__(self, expected):
        path = seal.BUILD / seal.LIBRARY
        require(seal.binary(path) == expected, "d50_binary")
        self.library = ctypes.CDLL(str(path))
        self.drain = self.library.D49Drain
        self.drain.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
        self.drain.restype = ctypes.c_int
        require(not self.read(), "d50_busy")


def build(report):
    header, source = seal.frozen_header(), seal.read(seal.SOURCE)
    report.update(source_sha256=sha(source), headers=HEADERS, compiler_calls=0, frozen_header_sha256=sha(header),
                  affine_rows_sha256=seal.ROWS_SHA, shared_ast=seal.shared_ast())
    with TemporaryDirectory(dir=seal.BUILD) as tmp:
        stage = Path(tmp)
        stage_headers(stage, tiles.OFFLINE)
        (stage / "d50_frozen.h").write_bytes(header)
        code = stage / seal.SOURCE.name
        code.write_bytes(source)
        destination = seal.BUILD / seal.LIBRARY
        require(not destination.exists(), "build_exists")
        report["compiler_calls"] += 1
        subprocess.run([
            "clang++", "-std=c++20", "-O3", "-fno-fast-math", "-ffp-contract=off", "-dynamiclib",
            "-mmacosx-version-min=15.0", "-framework", "Accelerate", "-isystem", str(stage),
            "-Wl,-install_name,@rpath/d50-synthesis.dylib", "-Wl,-exported_symbol,_RegisterCustomOps",
            "-Wl,-exported_symbol,_D49Drain", str(code), "-o", str(destination),
        ], check=True, timeout=90, stdin=subprocess.DEVNULL)
    report["dylib_sha256"] = seal.binary(destination)
    require(report["dylib_sha256"] != report["control_sha256"], "unchanged_native")


def graph_bytes(proto, shape, fused):
    channels, taps, dilation, frames = shape
    model = proto.FromString(tiles.graph_bytes(proto, channels, taps, dilation, frames))
    graph = model.graph
    graph.name = "d50_synthetic"
    for name in ("scale", "shift"):
        value = graph.input.add()
        value.CopyFrom(graph.input[1])
        value.name = name
    snake, conv = (type(node).FromString(node.SerializeToString()) for node in graph.node)
    del graph.node[:]
    if fused:
        model.opset_import.add(domain="adaptive.fast", version=1)
        snake.domain, snake.op_type = "adaptive.fast", "SpeechAffineSnake"
        snake.input[:] = ["x", "scale", "shift", "alpha", "inverse"]
    else:
        graph.node.add(name="multiply", op_type="Mul", input=["scale", "x"], output=["product"])
        graph.node.add(name="add", op_type="Add", input=["product", "shift"], output=["normalized"])
        snake.input[0] = "normalized"
    graph.node.extend([snake, conv])
    return model.SerializeToString()


def fixture_case(proto, rng, meter, case):
    import numpy as np

    channels, taps, _, frames = case["shape"]
    x = rng.standard_normal((1, channels, frames), dtype=np.float32)
    scale = rng.uniform(-2.0, 2.0, (1, channels, 1)).astype("f")
    shift = rng.standard_normal((1, channels, 1), dtype=np.float32)
    alpha = rng.uniform(0.1, 2.0, (1, channels, 1)).astype("f")
    x[0, 0, 0], scale[0, 0, 0], shift[0, 0, 0] = 1 + 2**-23, 1 - 2**-23, -1
    inputs = {
        "x": x, "scale": scale, "shift": shift, "alpha": alpha, "inverse": np.reciprocal(alpha),
        "w": rng.standard_normal((channels, channels, taps), dtype=np.float32) / np.float32((channels * taps)**0.5),
        "b": rng.standard_normal(channels, dtype=np.float32),
    }
    for value in inputs.values():
        value.setflags(write=False)
    original = [sha(v) for v in inputs.values()]
    for name, folder in (("control", seal.CONTROL), ("tiles", seal.BUILD)):
        graph = graph_bytes(proto, case["shape"], name == "tiles")
        case[name + "_graph"] = sha(graph)
        try:
            outputs = tiles.evaluate(graph, inputs, folder)
        finally:
            case[name + "_ops"] = meter.read()
        require(len(outputs) == 2 and all(v.dtype == np.float32 and v.shape == x.shape and v.flags.c_contiguous
                                         for v in outputs), "fixture_outputs")
        case[name] = [sha(v) for v in outputs]
        case["finite"] = all(bool(np.isfinite(v).all()) for v in outputs)
        case["inputs_unchanged"] = original == [sha(v) for v in inputs.values()]
        case["rounded_zero"] = int(outputs[0].view("u4")[0, 0, 0]) == 0
        require(case["finite"] and case["inputs_unchanged"] and case["rounded_zero"], "fixture_integrity")
        if name == "control":
            require(not case["control_ops"], "fixture_crossover")
            reference = outputs
        else:
            case["byte_equal"] = all(np.array_equal(a.view("u4"), b.view("u4"))
                                     for a, b in zip(reference, outputs, strict=True))
            require(case["byte_equal"], "fixture_difference")
            seal.tiles.operations(case["tiles_ops"], pairs=1)


def fixture(report):
    import numpy as np

    record, build_hash = seal.built(report["plan_sha256"])
    report.update(seed=49001, dylib_sha256=record["dylib_sha256"], build_sha256=build_hash, cases=[])
    meter = Meter(report["dylib_sha256"])
    rng = np.random.default_rng(report["seed"])
    with TemporaryDirectory(dir=seal.BUILD) as tmp:
        stage = Path(tmp)
        stage_headers(stage, tiles.OFFLINE)
        proto = model_class(stage)
        for shape in seal.tiles.fixture_grid():
            case = {"shape": shape}
            report["cases"].append(case)
            fixture_case(proto, rng, meter, case)
    seal.tiles.check_fixtures(report["cases"])


def timed(report, key, operation, *args):
    start, cpu = perf_counter_ns(), process_time_ns()
    try:
        return operation(*args)
    finally:
        report[key + "_ns"] = perf_counter_ns() - start
        report[key + "_cpu_ns"] = process_time_ns() - cpu


def graph(report):
    plan = report["plan_sha256"]
    built, build_hash = seal.built(plan)
    _, fixture_hash = seal.fixtures(plan, built, build_hash)
    report.update(build_sha256=build_hash, fixture_sha256=fixture_hash, dylib_sha256=built["dylib_sha256"])
    source, target = seal.CONTROL / seal.GRAPH, seal.BUILD / seal.GRAPH
    report["graph_sha256"] = {"control": seal.graph_hash(seal.CONTROL)}
    require(report["graph_sha256"]["control"] == seal.GRAPHS["control"] and not target.exists(), "graph_source")
    with TemporaryDirectory(dir=seal.BUILD) as tmp:
        stage = Path(tmp)
        stage_headers(stage, tiles.OFFLINE)
        proto = model_class(stage)
        report["profile"] = timed(report, "transform", transform, source, target, proto, "fused")
        report["graph_sha256"]["tiles"] = seal.graph_hash(seal.BUILD)
        require(report["graph_sha256"] == seal.GRAPHS and report["profile"] == seal.PROFILE, "fusion_identity")
        report["audit"] = timed(report, "audit", audit.compare, source, target, proto)


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("phase", choices=("build", "fixture", "graph"))
    phase = cli.parse_args(argv).phase
    require(os.environ.get("MLX_ENABLE_TF32") == "0", "fresh_precision")
    os.chdir(ROOT)
    require(seal.BUILD.resolve() == seal.BUILD and not seal.NATIVE.exists(), "native_destination")
    if phase == "build":
        seal.BUILD.mkdir(parents=True, mode=0o700, exist_ok=False)
    with (seal.BUILD / f"{phase}.json").open("xb") as target:
        start = perf_counter_ns()
        report = {"study": "D50", "MLX_ENABLE_TF32": "0", "phase": phase,
                  "status": "stopped", "protocol_sha256": seal.PROTOCOL_SHA}
        try:
            report.update(plan_sha256=seal.design().plan, runtime=version("onnxruntime"), machine=platform.machine(),
                          control_sha256=seal.binary(seal.CONTROL / seal.LIBRARY))
            require(platform.system() == "Darwin" and report["machine"] == "arm64" and report["runtime"] == "1.32.0"
                    and report["control_sha256"] == seal.CONTROL_SHA, "fixture_environment")
            {"build": build, "fixture": fixture, "graph": graph}[phase](report)
            report["status"] = "matched"
        except BaseException as exc:
            report["error"] = type(exc).__name__
            raise
        finally:
            children = resource.getrusage(resource.RUSAGE_CHILDREN)
            report.update(wall_ns=perf_counter_ns() - start, process_cpu_ns=process_time_ns(),
                          children_cpu_ns=round((children.ru_utime + children.ru_stime) * 1e9),
                          peak_child_rss_bytes=children.ru_maxrss,
                          peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            raw = encoded(report) + b"\n"
            target.write(raw)
    if phase == "graph":
        write_once(seal.NATIVE, seal.preview.encode(seal.native_receipt(report["plan_sha256"])))
    print(phase, report["status"], report["dylib_sha256"], sha(raw))


if __name__ == "__main__":
    main()
