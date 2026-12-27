from __future__ import annotations

import ctypes
import json
import os
import subprocess
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from scripts.build_synthesis_cpu import model_class, stage_headers
from scripts.synthesis_fast.bundle import HEADERS, digest
from scripts.synthesis_margin import graph as previous
from scripts.synthesis_margin.plan import STAGES

from .study import CLOCKS, DILATIONS, HERE, NAMES, RULES

DOMAIN = "adaptive.fourier"
CPP = HERE / "overlap.cpp"
LIBRARY = "synthesis.dylib"
ONNX = "vocoder.onnx"
WIDTH = 128


@contextmanager
def schema(work):
    with TemporaryDirectory(dir=work) as temp:
        directory = Path(temp)
        stage_headers(directory, HEADERS)
        yield model_class(directory)


def clock():
    return perf_counter_ns(), process_time_ns()


def elapsed(begin):
    end = clock()
    return {key: (b - a) / 1e6 for key, a, b in zip(CLOCKS, begin, end, strict=True)}


def threads():
    proc = ctypes.CDLL(None, use_errno=True)
    ids = (ctypes.c_uint64 * 512)()
    proc.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    count = proc.proc_pidinfo(os.getpid(), 6, 0, ctypes.byref(ids), ctypes.sizeof(ids))
    if count <= 0 or count >= ctypes.sizeof(ids):
        raise OSError(ctypes.get_errno(), "Cannot read local worker threads")
    return count // ctypes.sizeof(ctypes.c_uint64)


class Stat(ctypes.Structure):
    _fields_ = [(key, ctypes.c_uint64) for key in ("calls", "transformed", "samples", "dilation", "bytes")] + [
        ("elapsed", (ctypes.c_uint64 * 2) * len(NAMES))
    ]


class Counters:
    def __init__(self, library):
        self.handle = ctypes.CDLL(str(library))
        self.get = self.handle.SynthesisFourierStats
        self.get.argtypes = []
        self.get.restype = ctypes.POINTER(Stat)

    def snapshot(self):
        source = self.get()
        result = []
        for i in range(12):
            row = source[i]
            if not row.dilation:
                continue
            result.append(dict(layer=i, calls=row.calls, transformed=row.transformed, samples=row.samples,
                               dilation=row.dilation, bytes=row.bytes, timing={
                                   key: {name: t / 1e6 for name, t in zip(CLOCKS, row.elapsed[j], strict=True)}
                                   for j, key in enumerate(NAMES)
                               }))
        return result


def original(work):
    if not (work / "bundles").exists():
        previous.build(work)
    previous.verify(work)
    files = work / "bundles"
    if (digest(files / "margin" / ONNX) != RULES["parent"]["uncropped_vocoder_sha256"]
            or digest(STAGES / "utterance.onnx") != RULES["parent"]["utterance_sha256"]):
        raise ValueError("Expected the exact uncropped source")
    return json.loads((files / "verified.json").read_text())


def compile_library(work):
    with TemporaryDirectory(dir=work) as scratch:
        stage = Path(scratch)
        stage_headers(stage, HEADERS)
        baseline = previous.CPP.read_text()
        signature = "ORT_API_CALL RegisterCustomOps("
        if baseline.count(signature) != 1:
            raise ValueError("Changed base entry point")
        (stage / "uncropped.inc").write_text(baseline.replace(signature, "ORT_API_CALL RegisterUncroppedOps("))
        subprocess.run([
            "clang++", "-std=c++20", "-O3", "-ffp-contract=off", "-dynamiclib",
            "-mmacosx-version-min=15.0", "-framework", "Accelerate", "-isystem", str(stage),
            "-iquote", str(previous.CPP.parent), "-Wl,-install_name,@rpath/synthesis.dylib",
            "-Wl,-exported_symbol,_RegisterCustomOps", "-Wl,-exported_symbol,_SynthesisFourierStats",
            str(CPP), "-o", str(stage / LIBRARY),
        ], stdin=subprocess.DEVNULL, check=True, timeout=60)
        (stage / LIBRARY).rename(work / LIBRARY)
    return dict(source=digest(CPP), compiled=digest(work / LIBRARY))


def convert(node, layer, minimum):
    node.domain, node.op_type = DOMAIN, "SpeechFourier"
    for key, value in (("fourier_layer", layer), ("fourier_minimum", minimum)):
        node.attribute.add(name=key, type=2, i=value)


def rewrite(model, thresholds):
    weights = {x.name: tuple(x.dims) for x in model.graph.initializer}
    calls = []
    other = 0
    for node in model.graph.node:
        if (node.domain, node.op_type) != ("adaptive.speech", "SpeechConv"):
            continue
        if weights[node.input[1]] != (128, 128, 11):
            other += 1
            continue
        attrs = {item.name: item.i if item.type == 2 else list(item.ints) for item in node.attribute}
        dilation, = attrs["dilations"]
        if (dilation not in DILATIONS or weights[node.input[2]] != (128,) or
                attrs != dict(dilations=[dilation], group=1, kernel_shape=[11], pads=[5 * dilation] * 2, strides=[1])):
            raise ValueError("Unexpected hot convolution parameters")
        convert(node, len(calls), thresholds[str(dilation)])
        calls.append(dict(name=node.name, dilation=dilation))
    if (Counter(str(x["dilation"]) for x in calls) != RULES["hypothesis"]["dilations"]
            or other != 36 or len({n["name"] for n in calls}) != 12):
        raise ValueError("Unexpected generator structure")
    model.opset_import.add(domain=DOMAIN, version=1)
    return calls


def variant(work, name, thresholds):
    if name not in ("direct", "candidate"):
        raise ValueError("Unexpected operator set")
    original(work)
    directory = work / name / "bundles/margin"
    directory.mkdir(parents=True, exist_ok=False)
    os.link(work / LIBRARY, directory / LIBRARY)
    begin = clock()
    with schema(work) as proto:
        model = proto.FromString((work / "bundles/margin" / ONNX).read_bytes())
        calls = rewrite(model, thresholds)
        (directory / ONNX).write_bytes(model.SerializeToString())
    return dict(prepare=elapsed(begin), graph=digest(directory / ONNX), library=digest(directory / LIBRARY),
                layers=calls, thresholds=thresholds)


def graph_input(field, name, dims):
    tensor = field.add(name=name).type.tensor_type
    tensor.elem_type = 1
    for d in dims:
        if isinstance(d, str):
            tensor.shape.dim.add(dim_param=d)
        else:
            tensor.shape.dim.add(dim_value=d)


def micrograph(proto, kernel, bias, dilation, lower=None):
    model = proto(ir_version=9)
    for domain, opset in (("", 20), ("adaptive.speech", 1), (DOMAIN, 1)):
        model.opset_import.add(domain=domain, version=opset)
    graph = model.graph
    graph.name = "fourier_operator"
    graph_input(graph.input, "x", (1, WIDTH, "time"))
    graph_input(graph.output, "result", (1, WIDTH, "time"))
    for name, value in (("w", kernel), ("b", bias)):
        graph.initializer.add(name=name, dims=list(value.shape), data_type=1, raw_data=value.tobytes())
    op = graph.node.add(name="operator", domain="adaptive.speech", op_type="SpeechConv",
                        input=["x", "w", "b"], output=["result"])
    op.attribute.add(name="group", type=2, i=1)
    for key, values in (("dilations", [dilation]), ("kernel_shape", [11]), ("pads", [5 * dilation] * 2), ("strides", [1])):
        op.attribute.add(name=key, type=7, ints=values)
    if lower is not None:
        convert(op, 0, lower)
    return model.SerializeToString()
