from __future__ import annotations

import argparse
import ctypes
import os
import platform
import resource
import subprocess
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from scripts import decode_d49_seal as seal
from scripts.build_synthesis_cpu import HEADERS, model_class, stage_headers
from scripts.reasoning_audio_repair.common import ROOT, encoded, require, sha, write_once


OFFLINE = ROOT / "out/synthesis/pinned"


class Meter:
    def __init__(self, expected):
        path = seal.BUILD / seal.LIBRARY
        require(seal.binary(path) == expected, "d49_binary")
        self.library = ctypes.CDLL(str(path))
        self.drain = self.library.D49Drain
        self.drain.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
        self.drain.restype = ctypes.c_int
        require(not self.read(), "d49_busy")

    def read(self):
        values = (ctypes.c_uint64 * (96 * 12))()
        count = self.drain(values, len(values))
        require(0 <= count <= 96, "d49_drain")
        return [values[i:i + 12] for i in range(0, count * 12, 12)]


def build(report):
    report.update(source_sha256=sha(seal.read(seal.SOURCE)), headers=HEADERS, compiler_calls=0)
    with TemporaryDirectory(dir=seal.BUILD) as tmp:
        stage = Path(tmp)
        stage_headers(stage, OFFLINE)
        destination = seal.BUILD / seal.LIBRARY
        report["compiler_calls"] += 1
        subprocess.run([
            "clang++", "-std=c++20", "-O3", "-ffp-contract=off", "-dynamiclib",
            "-mmacosx-version-min=15.0", "-framework", "Accelerate", "-isystem", str(stage),
            "-Wl,-install_name,@rpath/d49-synthesis.dylib", "-Wl,-exported_symbol,_RegisterCustomOps",
            "-Wl,-exported_symbol,_D49Drain", str(seal.SOURCE), "-o", str(destination),
        ], check=True, timeout=90, stdin=subprocess.DEVNULL)
    report["dylib_sha256"] = seal.binary(destination)
    require(report["dylib_sha256"] != report["control_sha256"], "unchanged_native")


def graph_bytes(proto, channels, taps, dilation, frames):
    model = proto(ir_version=9)
    model.opset_import.add(version=20)
    model.opset_import.add(domain="adaptive.speech", version=1)
    graph = model.graph
    graph.name = "d49_synthetic"
    audio = [1, channels, frames]
    scales = [1, channels, 1]
    shapes = {"x": audio, "alpha": scales, "inverse": scales, "w": [channels, channels, taps], "b": [channels]}
    for collection, entries in ((graph.input, shapes), (graph.output, {"snake": audio, "conv": audio})):
        for name, dims in entries.items():
            kind = collection.add(name=name).type.tensor_type
            kind.elem_type = 1
            for dim in dims:
                kind.shape.dim.add(dim_value=dim)
    graph.node.add(name="activate", domain="adaptive.speech", op_type="SpeechSnake",
                   input=["x", "alpha", "inverse"], output=["snake"])
    op = graph.node.add(name="convolve", domain="adaptive.speech", op_type="SpeechConv",
                        input=["snake", "w", "b"], output=["conv"])
    op.attribute.add(name="group", type=2, i=1)
    for key, values in (("strides", [1]), ("kernel_shape", [taps]), ("dilations", [dilation]),
                        ("pads", [dilation * (taps // 2)] * 2)):
        op.attribute.add(name=key, type=7, ints=values)
    return model.SerializeToString()


def evaluate(graph, inputs, folder):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.register_custom_ops_library(str(folder / seal.LIBRARY))
    session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
    require(session.get_providers() == ["CPUExecutionProvider"], "fixture_provider")
    return session.run(["snake", "conv"], inputs)


def fixture_case(proto, rng, meter, case):
    import numpy as np

    channels, taps, dilation, frames = case["shape"]
    graph = graph_bytes(proto, channels, taps, dilation, frames)
    alpha = rng.uniform(0.1, 2.0, (1, channels, 1)).astype("f")
    inputs = {
        "x": rng.standard_normal((1, channels, frames), dtype=np.float32),
        "alpha": alpha, "inverse": np.reciprocal(alpha),
        "w": rng.standard_normal((channels, channels, taps), dtype=np.float32) / np.float32((channels * taps)**0.5),
        "b": rng.standard_normal(channels, dtype=np.float32),
    }
    for value in inputs.values():
        value.setflags(write=False)
    original = [sha(v) for v in inputs.values()]
    case["finite"] = True
    for name, folder in (("control", seal.CONTROL), ("tiles", seal.BUILD)):
        try:
            outputs = evaluate(graph, inputs, folder)
        finally:
            case[name + "_ops"] = meter.read()
        require(len(outputs) == 2 and all(v.dtype == np.float32 and v.shape == inputs["x"].shape
                                         and v.flags.c_contiguous for v in outputs), "fixture_outputs")
        case[name] = [sha(v) for v in outputs]
        case["finite"] = all(bool(np.isfinite(v).all()) for v in outputs)
        require(case["finite"] and original == [sha(v) for v in inputs.values()], "fixture_integrity")
        if name == "control":
            require(not case["control_ops"], "fixture_crossover")
            reference = outputs
        else:
            case["byte_equal"] = all(np.array_equal(a.view("u4"), b.view("u4"))
                                     for a, b in zip(reference, outputs, strict=True))
            require(case["byte_equal"], "fixture_difference")
            seal.operations(case["tiles_ops"], pairs=1)


def fixture(report):
    import numpy as np

    record, build_hash = seal.built(report["plan_sha256"])
    report.update(seed=49001, dylib_sha256=record["dylib_sha256"], build_sha256=build_hash, cases=[])
    meter = Meter(report["dylib_sha256"])
    rng = np.random.default_rng(report["seed"])
    frames = [1, 383, 384, 385, 768, 769, 1153, 3961, 27121] * 2
    grid = list(product([128, 256], [3, 7, 11], [1, 3, 5]))
    shapes = [[*args, n] for args, n in zip(grid, frames, strict=True)] + [[128, 11, 5, 57345], [256, 7, 3, 11469]]
    with TemporaryDirectory(dir=seal.BUILD) as tmp:
        stage = Path(tmp)
        stage_headers(stage, OFFLINE)
        proto = model_class(stage)
        for shape in shapes:
            case = {"shape": shape}
            report["cases"].append(case)
            fixture_case(proto, rng, meter, case)
    seal.check_fixtures(report["cases"])


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("phase", choices=("build", "fixture"))
    phase = cli.parse_args(argv).phase
    os.chdir(ROOT)
    require(seal.BUILD.resolve() == seal.BUILD and not seal.NATIVE.exists(), "native_destination")
    if phase == "build":
        seal.BUILD.mkdir(parents=True, mode=0o700, exist_ok=False)
    with (seal.BUILD / f"{phase}.json").open("xb") as target:
        start = perf_counter_ns()
        report = {"study": "D49", "phase": phase, "status": "stopped", "protocol_sha256": seal.PROTOCOL_SHA}
        try:
            report.update(plan_sha256=seal.design().plan, runtime=version("onnxruntime"), machine=platform.machine(),
                          control_sha256=seal.binary(seal.CONTROL / seal.LIBRARY))
            require(platform.system() == "Darwin" and report["machine"] == "arm64" and report["runtime"] == "1.32.0"
                    and report["control_sha256"] == seal.CONTROL_SHA, "fixture_environment")
            (build if phase == "build" else fixture)(report)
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
    if phase == "fixture":
        write_once(seal.NATIVE, seal.preview.encode(seal.native_receipt(report["plan_sha256"])))
    print(phase, report["status"], report["dylib_sha256"], sha(raw))


if __name__ == "__main__":
    main()
