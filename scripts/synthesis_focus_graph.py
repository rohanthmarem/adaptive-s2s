from __future__ import annotations

import fcntl
import hashlib
import json
import math
import mmap
import shutil
import tempfile
from pathlib import Path

import numpy as np
from google.protobuf.internal.decoder import _DecodeVarint
from google.protobuf.internal.encoder import _VarintBytes

from spoken_reasoning import GRAPH, KERNELS, ROOT, digest, write_json

SOURCE = ROOT / "out/synthesis/accelerate"
DEST = ROOT / "out/synthesis/focus/native/bundle"
DURATION = "/encoder/Gather"
SUM = "/encoder/CumSum"
PITCH = "/decoder/decoder/Unsqueeze"
NORM = "/decoder/decoder/Unsqueeze_1"
PREFIX = "/word_focus/"


def fields(buffer, pos, end):
    while pos < end:
        start = pos
        tag, pos = _DecodeVarint(buffer, pos)
        if tag & 7 == 2:
            length, pos = _DecodeVarint(buffer, pos)
            stop = pos + length
        elif tag & 7 == 0:
            _, stop = _DecodeVarint(buffer, pos)
        else:
            raise ValueError("Unexpected ONNX model field type")
        if stop > end:
            raise ValueError("Truncated ONNX field")
        yield tag >> 3, start, pos, stop
        pos = stop


def uncached(file):
    if hasattr(fcntl, "F_NOCACHE"):
        fcntl.fcntl(file.fileno(), fcntl.F_NOCACHE, 1)
    return file


def graph_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(uncached(stream), "sha256").hexdigest()


def controls(graph, cumulative, pitch, norm, pitch_output, norm_output):
    from onnx import TensorProto as T, helper, numpy_helper

    graph.input.extend((
        helper.make_tensor_value_info("focus_frames", T.INT64, ["sequence_length"]),
        helper.make_tensor_value_info("focus_edges", T.INT64, [4]),
        helper.make_tensor_value_info("focus_pitch", T.FLOAT, [1]),
        helper.make_tensor_value_info("focus_norm", T.FLOAT, [1]),
    ))
    nodes = []

    def constant(name, value, dtype=np.float32):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), PREFIX + name))
        return PREFIX + name

    def op(kind, name, *inputs, output=None, **attributes):
        result = output or PREFIX + name
        nodes.append(helper.make_node(kind, inputs, [result], name=PREFIX + name, **attributes))
        return result

    zero = constant("zero", 0)
    one = constant("one", 1)
    half = constant("half", 0.5)
    steps = op("Gather", "steps", cumulative, "focus_edges")
    boundaries = op("Mul", "bounds", op("Cast", "times", steps, to=T.FLOAT), constant("double", 2))
    left, first, last, right = [PREFIX + k for k in ("left", "first", "last", "right")]
    nodes.append(helper.make_node(
        "Split", [boundaries], [left, first, last, right], name=PREFIX + "split", axis=0, num_outputs=4,
    ))
    center = op("Mul", "center", op("Add", "sum", first, last), half)
    shape = op("Shape", "shape", pitch)
    size = op("Gather", "size", shape, constant("axis", 2, np.int64))
    times = op("Range", "index", constant("begin", 0, np.int64), size, constant("step", 1, np.int64))
    at = op("Add", "at", op("Cast", "frame", times, to=T.FLOAT), half)
    attack = op("Max", "attack", one, op("Sub", "attack_frames", center, left))
    release = op("Max", "release", one, op("Sub", "release_frames", right, center))
    up = op("Div", "up", op("Sub", "elapsed", at, left), attack)
    down = op("Div", "down", op("Sub", "remaining", right, at), release)
    ramp = op("Mul", "wide", op("Min", "ramp", up, down), constant("width", 1.6))
    phase = op("Mul", "phase", op("Clip", "clip", ramp, zero, one), constant("pi", math.pi))
    weight = op("Mul", "weight", op("Sub", "haversine", one, op("Cos", "cos", phase)), half)
    gain = op("Exp", "gain", op("Mul", "log_pitch", weight, "focus_pitch"))
    voiced = op("Greater", "voiced", pitch, constant("floor", 55))
    op("Where", "pitch", voiced, op("Mul", "shift", pitch, gain), pitch, output=pitch_output)
    op("Add", "norm", norm, op("Mul", "level", weight, "focus_norm"), output=norm_output)
    return nodes


def inject(graph):
    from onnx import TensorProto as T, helper

    if [t.name for t in graph.input] != ["tokens", "style", "speed"] or [t.name for t in graph.output] != ["audio"]:
        raise ValueError("Expected the original Kokoro CPU graph")
    nodes = {node.name: node for node in graph.node}
    for name, kind, uses in (
        (DURATION, "Gather", {SUM}),
        (PITCH, "Unsqueeze", {"/decoder/decoder/F0_conv/Conv", "/decoder/decoder/generator/f0_upsamp/Resize"}),
        (NORM, "Unsqueeze", {"/decoder/decoder/N_conv/Conv"}),
    ):
        node = nodes.get(name)
        if node is None or node.op_type != kind or len(node.output) != 1 or (
            {n.name for n in graph.node if node.output[0] in n.input} != uses
        ):
            raise ValueError(f"Unexpected consumers of {name}")
    indices = {n.name: i for i, n in enumerate(graph.node)}
    if not indices[DURATION] < indices[SUM] < indices[PITCH] == indices[NORM] - 1:
        raise ValueError("Changed order of the native predictors")
    raw_pitch, raw_norm, raw_durations = (PREFIX + k for k in ("raw_pitch", "raw_norm", "raw_duration"))
    duration, pitch, norm = [nodes[name].output[0] for name in (DURATION, PITCH, NORM)]
    nodes[DURATION].output[0] = raw_durations
    nodes[PITCH].output[0] = raw_pitch
    nodes[NORM].output[0] = raw_norm
    extra = controls(graph, nodes[SUM].output[0], raw_pitch, raw_norm, pitch, norm)
    for node in reversed(extra):
        graph.node.insert(indices[NORM] + 1, node)
    graph.node.insert(indices[DURATION] + 1, helper.make_node(
        "Add", [raw_durations, "focus_frames"], [duration], name=PREFIX + "durations",
    ))
    graph.node.append(helper.make_node("Identity", [duration], ["focus_steps"], name=PREFIX + "clock"))
    graph.output.append(helper.make_tensor_value_info("focus_steps", T.INT64, ["sequence_length"]))


def transform(source, output):
    from onnx import GraphProto

    with source.open("rb") as reader, mmap.mmap(reader.fileno(), 0, access=mmap.ACCESS_READ) as data:
        (_, graph_tag, start, end), = [f for f in fields(data, 0, len(data)) if f[0] == 7]
        weights = [(first, last) for key, first, _, last in fields(data, start, end) if key == 5]
        if not weights or any(x[1] != y[0] for x, y in zip(weights, weights[1:])):
            raise ValueError("Expected a contiguous Kokoro weight section")
        first, last = weights[0][0], weights[-1][1]
        graph = GraphProto.FromString(data[start:first] + data[last:end])
        inject(graph)
        compact = graph.SerializeToString()
        prefix = data[:graph_tag] + _VarintBytes(7 * 8 + 2) + _VarintBytes(len(compact) + last - first)
        suffix = data[end:]
    with source.open("rb") as reader, output.open("xb") as writer:
        uncached(reader)
        uncached(writer)
        writer.write(prefix)
        writer.write(compact)
        reader.seek(first)
        left = last - first
        while left:
            chunk = reader.read(min(2**20, left))
            if not chunk:
                raise ValueError("Kokoro weights truncated during copy")
            writer.write(chunk)
            left -= len(chunk)
        writer.write(suffix)
    return dict(initializers_copied=len(weights), weight_section_bytes=last - first, nodes=len(graph.node))


def build(source: Path = SOURCE, destination: Path = DEST):
    model, library = source / "kokoro.onnx", source / "synthesis.dylib"
    if graph_digest(model) != GRAPH or digest(library) != KERNELS:
        raise ValueError("Requires the measured Accelerate bundle")
    expected = dict(source=GRAPH, library=KERNELS, builder=digest(Path(__file__)))
    if destination.exists():
        meta = json.loads((destination / "manifest.json").read_text())
        if (
            any(meta.get(k) != v for k, v in expected.items())
            or graph_digest(destination / "kokoro.onnx") != meta["graph"]
            or digest(destination / "synthesis.dylib") != KERNELS
        ):
            raise ValueError("Existing native bundle changed")
        return meta
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as session:
        stage = Path(session) / "bundle"
        stage.mkdir()
        metadata = transform(model, stage / "kokoro.onnx")
        shutil.copyfile(library, stage / "synthesis.dylib")
        meta = dict(**expected, **metadata, graph=graph_digest(stage / "kokoro.onnx"))
        write_json(stage / "manifest.json", meta)
        stage.rename(destination)
    return meta


if __name__ == "__main__":
    print(build())
