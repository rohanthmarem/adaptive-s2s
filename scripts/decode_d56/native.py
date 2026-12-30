from __future__ import annotations

import ctypes
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import decode_d49 as tiles
from scripts import decode_d49_native as original
from scripts import decode_d49_seal as seal
from scripts.build_synthesis_cpu import HEADERS, model_class, stage_headers
from scripts.reasoning_audio_repair.common import check_id, encoded, pin, require, sha

from .contract import BUILD, OUTPUT, SOURCE


class Meter(original.Meter):
    def __init__(self, expected):
        path = BUILD / seal.LIBRARY
        require(seal.binary(path) == expected, "binary_identity")
        self.library = ctypes.CDLL(str(path))
        self.drain = self.library.D49Drain
        self.drain.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
        self.drain.restype = ctypes.c_int
        self.library.D56Begin.argtypes = (ctypes.c_int,)
        self.library.D56Begin.restype = ctypes.c_int
        self.library.D56End.argtypes = (ctypes.POINTER(ctypes.c_int),)
        self.library.D56End.restype = ctypes.c_int
        require(not self.read(), "dirty_library")

    def begin(self, tiled):
        require(type(tiled) is bool and self.library.D56Begin(int(tiled)) == 0, "scope_enter")

    def end(self):
        counts = (ctypes.c_int * 3)()
        require(self.library.D56End(counts) == 0, "scope_leave")
        return list(counts)


def routed_voice(base, meter, trace):
    class Voice(tiles.measured_voice(base, meter, trace)):
        def synthesize(self, *args, **kwargs):
            jobs = trace["jobs"]
            if jobs:
                key, target = "scope", jobs[-1]
                require(len(jobs) <= 4 and target["preview"] is (len(jobs) == 1)
                        and not target["finished"], "preview_route")
            else:
                key, target = "warm_scope", trace
            require(key not in target and trace["variant"] in ("control", "tiles"), "duplicate_creation")
            target[key] = None
            if trace["variant"] == "control":
                return super().synthesize(*args, **kwargs)
            meter.begin(len(jobs) == 1)
            try:
                return super().synthesize(*args, **kwargs)
            finally:
                target[key] = meter.end()

    return Voice


def check_route(variant, index, scope, records):
    require(variant in ("control", "tiles") and type(index) is int and -1 <= index <= 3, "call_slot")
    tiled = variant == "tiles" and index == 0
    expected = [int(tiled), 48, 48] if variant == "tiles" else None
    require(encoded(scope) == encoded(expected), "route_counts")
    return seal.operations(records, 48 if tiled else 0)


def identity(report):
    report.update(runtime=version("onnxruntime"), machine=platform.machine(),
                  control_sha256=seal.binary(seal.CONTROL / seal.LIBRARY), headers=HEADERS)
    require(platform.system() == "Darwin" and report["machine"] == "arm64" and report["runtime"] == "1.32.0"
            and report["control_sha256"] == seal.CONTROL_SHA, "native_environment")


def build(report):
    identity(report)
    destination = BUILD / seal.LIBRARY
    require(not destination.exists() and not destination.is_symlink(), "binary_exists")
    report.update(source_sha256=sha(seal.read(SOURCE)), compiler_calls=0)
    with TemporaryDirectory(dir=BUILD) as tmp:
        stage = Path(tmp)
        stage_headers(stage, original.OFFLINE)
        report["compiler_calls"] += 1
        subprocess.run([
            "clang++", "-std=c++20", "-O3", "-ffp-contract=off", "-dynamiclib",
            "-mmacosx-version-min=15.0", "-framework", "Accelerate", "-isystem", str(stage),
            "-Wl,-install_name,@rpath/d56-synthesis.dylib", "-Wl,-exported_symbol,_RegisterCustomOps",
            "-Wl,-exported_symbol,_D49Drain", "-Wl,-exported_symbol,_D56Begin", "-Wl,-exported_symbol,_D56End",
            str(SOURCE), "-o", str(destination),
        ], check=True, timeout=90, stdin=subprocess.DEVNULL)
    report["dylib_sha256"] = seal.binary(destination)
    require(report["dylib_sha256"] != seal.CONTROL_SHA, "unchanged_library")


def check_cases(cases):
    grid = seal.fixture_grid()
    require(type(cases) is list and len(cases) == len(grid) == 20, "fixture_count")
    unique = set()
    matched = 0
    for case, shape in zip(cases, grid, strict=True):
        require(encoded(case["shape"]) == encoded(shape) and case["finite"] is True and case["unchanged"] is True
                and case["control_ops"] == [] and len(case["routes"]) == 3, "fixture_identity")
        channels, taps, dilation, frames = shape
        dimensions = pin(sorted([[channels, frames, 0, 0], [channels, frames, taps, dilation]]))
        reference = case["control"]
        require(type(reference) is list and len(reference) == 2, "output_count")
        unique.update(check_id(value) for value in reference)
        for record, flag in zip(case["routes"], (0, 1, 0), strict=True):
            require(encoded(record["scope"]) == encoded([flag, 1, 1]) and record["outputs"] == reference,
                    "fixture_route")
            ops = seal.operations(record["ops"], flag)
            if flag:
                snake, convolution = record["ops"]
                require(ops["dimensions_sha256"] == dimensions and snake[:4] == [channels, frames, 0, 0]
                        and convolution[:4] == [channels, frames, taps, dilation], "fixture_shape")
            matched += len(reference)
    require(len(unique) == 40 and matched == 120, "fixture_coverage")
    return matched


def session_for(graph):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.register_custom_ops_library(str(BUILD / seal.LIBRARY))
    session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
    require(session.get_providers() == ["CPUExecutionProvider"], "fixture_provider")
    return session


def fixture_case(proto, rng, meter, case):
    import numpy as np

    channels, taps, dilation, frames = case["shape"]
    graph = original.graph_bytes(proto, channels, taps, dilation, frames)
    alpha = rng.uniform(0.1, 2.0, (1, channels, 1)).astype("f")
    inputs = {
        "x": rng.standard_normal((1, channels, frames), dtype=np.float32),
        "alpha": alpha, "inverse": np.reciprocal(alpha),
        "w": rng.standard_normal((channels, channels, taps), dtype=np.float32) / np.float32((channels * taps)**0.5),
        "b": rng.standard_normal(channels, dtype=np.float32),
    }
    for value in inputs.values():
        value.setflags(write=False)
    hashes = [sha(v) for v in inputs.values()]

    def capture(outputs):
        require(len(outputs) == 2 and all(v.dtype == np.float32 and v.shape == inputs["x"].shape
                                         and v.flags.c_contiguous for v in outputs), "fixture_outputs")
        case.update(finite=all(bool(np.isfinite(v).all()) for v in outputs),
                    unchanged=hashes == [sha(v) for v in inputs.values()])
        require(case["finite"] and case["unchanged"], "fixture_integrity")
        return [sha(v) for v in outputs]

    try:
        control = original.evaluate(graph, inputs, seal.CONTROL)
    finally:
        case["control_ops"] = meter.read()
    case.update(control=capture(control), routes=[])
    require(not case["control_ops"], "control_crossover")
    session = session_for(graph)
    for tiled in (False, True, False):
        record = {}
        case["routes"].append(record)
        meter.begin(tiled)
        try:
            outputs = session.run(["snake", "conv"], inputs)
        finally:
            record["scope"] = meter.end()
            record["ops"] = meter.read()
        record["outputs"] = capture(outputs)
        require(record["scope"] == [int(tiled), 1, 1] and record["outputs"] == case["control"]
                and all(np.array_equal(a.view("u4"), b.view("u4")) for a, b in zip(control, outputs, strict=True)),
                "fixture_difference")
        seal.operations(record["ops"], int(tiled))
        del outputs


def fixture(report, build_record):
    import numpy as np

    identity(report)
    report.update(seed=49001, dylib_sha256=build_record["dylib_sha256"], cases=[])
    meter = Meter(report["dylib_sha256"])
    rng = np.random.default_rng(report["seed"])
    with TemporaryDirectory(dir=OUTPUT / "fixture") as tmp:
        stage = Path(tmp)
        stage_headers(stage, original.OFFLINE)
        proto = model_class(stage)
        for shape in seal.fixture_grid():
            case = {"shape": shape}
            report["cases"].append(case)
            fixture_case(proto, rng, meter, case)
    report["matched_outputs"] = check_cases(report["cases"])
