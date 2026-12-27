from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from scripts.build_synthesis_cpu import ROOT, model_class, stage_headers

SOURCE = ROOT / "out/synthesis/accelerate"
HEADERS = ROOT / "out/synthesis/pinned"
VOICE_PATH = ROOT / "out/encoder_v6/verified_synthesis/voices-v1.0.bin"
CPP = Path(__file__).with_name("kernels.cpp")
REFERENCE_CPP = ROOT / "scripts/synthesis_cpu.cpp"
CONTROL = {
    "kokoro.onnx": "b9e5078fa7bd7ee6ad5bed9931d28f9442b4c8effc4535c116516e318d24896c",
    "synthesis.dylib": "371e08dba595c57683e79f95844c0c514fd429e7416dc18bf0664ee59970ce3f",
}
VOICE_HASH = "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"
SOURCE_HASH = "4dc6d78d75ce56cfe9fc9574dbaef6743d0ec5fbfd7e3e13d063ac8973c799f7"
DOMAIN = "adaptive.fast"
MODES = ("fused", "static", "combined")
FILTER_24 = ((6, 0, 0), (-4, -4, -4), (-4, 4, -4), (1, 2, 4), (1, -2, 4), (0, 0, 24))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_source():
    for name, checksum in CONTROL.items():
        if digest(SOURCE / name) != checksum:
            raise ValueError(f"Expected the frozen Accelerate {name}")
    if digest(REFERENCE_CPP) != SOURCE_HASH or digest(VOICE_PATH) != VOICE_HASH:
        raise ValueError("Unexpected reference source or voice pack")
    if platform.system() != "Darwin" or platform.machine() != "arm64" or version("onnxruntime") != "1.32.0":
        raise RuntimeError("This comparison is pinned to macOS arm64 and ONNX Runtime 1.32.0")


def pack(filters):
    import numpy as np

    if filters.ndim != 3 or filters.shape[0] != filters.shape[1] or filters.shape[2] not in (3, 7, 11):
        raise ValueError("Expected square 1D convolution kernels")
    channels, _, taps = filters.shape
    groups = (taps + 2) // 3
    wide = np.zeros((channels, channels, 3 * groups), np.float64)
    wide[:, :, :taps] = filters
    a, b, c = (wide[:, :, i::3] for i in range(3))
    out = np.empty((6, channels, channels, groups), dtype="<f4")
    for i, (x, y, z) in enumerate(FILTER_24):
        out[i] = ((x * a + y * b) + z * c) / 24
    if not np.isfinite(out).all():
        raise ValueError("Invalid transformed coefficients")
    return out


def transform_tensor(tensor, taps):
    import numpy as np

    dims = tuple(tensor.dims)
    if (tensor.data_type != 1 or len(dims) != 3 or dims[0] not in (128, 256) or dims[0] != dims[1]
            or dims[-1] != taps or tensor.float_data or tensor.external_data or tensor.data_location):
        raise ValueError(f"Unexpected initializer layout for {tensor.name}")
    weights = np.frombuffer(tensor.raw_data, dtype="<f4").reshape(dims)
    converted = pack(weights)
    tensor.dims[:] = converted.shape
    tensor.raw_data = converted.tobytes()
    return dims


def affine_inputs(snake, producers, uses):
    value, alpha, inverse = snake.input
    addition = producers[value]
    if addition.op_type != "Add" or "/adain" not in addition.name or len(addition.input) != 2:
        raise ValueError(f"Expected affine addition before {snake.name}")
    product, bias = addition.input
    scale_op = producers[product]
    if scale_op.op_type != "Mul" or "/adain" not in scale_op.name or len(scale_op.input) != 2:
        raise ValueError(f"Expected affine multiplication before {snake.name}")
    scale, features = scale_op.input
    if producers[scale].op_type != "Add" or producers[features].op_type != "Div":
        raise ValueError(f"Unexpected normalisation inputs for {snake.name}")
    if uses[product] != 1 or uses[value] != 1 or scale_op.domain or addition.domain:
        raise ValueError("Refusing to remove an observed or custom affine result")
    return (features, scale, bias, alpha, inverse), {addition.name, scale_op.name}


def eligible_filter(node):
    attrs = {a.name: a.i if a.type == 2 else tuple(a.ints) for a in node.attribute}
    taps, = attrs["kernel_shape"]
    dilation, = attrs["dilations"]
    pad = taps // 2 * dilation
    if (taps not in (3, 7, 11) or dilation not in (1, 3, 5) or len(node.input) != 3 or
            attrs != dict(kernel_shape=(taps,), dilations=(dilation,), pads=(pad, pad), group=1, strides=(1,))):
        raise ValueError(f"Unknown filter shape at {node.name}")
    return taps if dilation == 1 else 0


def rewrite(nodes, mode):
    if mode not in MODES:
        raise ValueError("Unknown candidate")
    producers = {s: n for n in nodes for s in n.output if s}
    uses = Counter(s for n in nodes for s in n.input)
    removed, weights = set(), {}
    fused = 0
    for n in nodes:
        if n.domain != "adaptive.speech" or "/generator/" not in n.name:
            continue
        if n.op_type == "SpeechSnake" and mode != "static":
            inputs, discard = affine_inputs(n, producers, uses)
            removed.update(discard)
            n.input[:] = inputs
            n.domain, n.op_type = DOMAIN, "SpeechAffineSnake"
            fused += 1
        elif n.op_type == "SpeechConv" and mode != "fused":
            taps = eligible_filter(n)
            if taps:
                name = n.input[1]
                if uses[name] != 1:
                    raise ValueError(f"Cannot change shared filter {name}")
                weights[name] = taps
                n.domain, n.op_type = DOMAIN, "SpeechStaticConv"
    if fused != (0 if mode == "static" else 48) or len(removed) != 2 * fused:
        raise ValueError(f"Expected all 48 affine boundaries or none, found {fused}")
    if len(weights) != (0 if mode == "fused" else 32):
        raise ValueError(f"Expected all 32 unit-dilation filters or none, found {len(weights)}")
    kept = [n for n in nodes if n.name not in removed]
    if len(nodes) - len(kept) != len(removed):
        raise ValueError("Node identities must be unique")
    return kept, weights, fused


def varint(value):
    if not 0 <= value < 2**64:
        raise ValueError("Integer outside protobuf range")
    encoded = bytearray()
    while value >= 128:
        encoded.append((value & 127) | 128)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def integer(stream):
    result = 0
    for offset in range(0, 70, 7):
        byte = stream.read(1)
        if not byte:
            raise ValueError("Truncated protobuf")
        result |= (byte[0] & 127) << offset
        if byte[0] < 128 and result < 2**64:
            return result
    raise ValueError("Invalid protobuf integer")


@dataclass(frozen=True, slots=True)
class Field:
    number: int
    start: int
    payload: int
    end: int


def fields(stream, start, end):
    position = start
    while position < end:
        stream.seek(position)
        tag = integer(stream)
        number, wire = divmod(tag, 8)
        if not number or wire not in (0, 1, 2, 5):
            raise ValueError("Unsupported protobuf field")
        if wire == 0:
            integer(stream)
            size = 0
        else:
            size = integer(stream) if wire == 2 else 8 if wire == 1 else 4
        stop = stream.tell() + size
        if stop > end:
            raise ValueError("Protobuf field overruns enclosing message")
        yield Field(number, position, stream.tell(), stop)
        position = stop


def payload(stream, field):
    stream.seek(field.payload)
    raw = stream.read(field.end - field.payload)
    if len(raw) != field.end - field.payload:
        raise ValueError("Unexpected end of graph")
    return raw


def emit(target, number, raw):
    target.write(varint(8 * number + 2))
    target.write(varint(len(raw)))
    target.write(raw)


def transfer(stream, target, start, end):
    stream.seek(start)
    remaining = end - start
    while remaining:
        data = stream.read(min(remaining, 1 << 20))
        if not data:
            raise ValueError("Truncated graph")
        target.write(data)
        remaining -= len(data)


def transform(source, destination, proto, mode):
    node_type = type(proto().graph.node.add())
    tensor_type = type(proto().graph.initializer.add())
    with source.open("rb") as src, tempfile.TemporaryFile(dir=destination.parent) as graph:
        limit = source.stat().st_size
        outer, = (x for x in fields(src, 0, limit) if x.number == 7)
        entries = list(fields(src, outer.payload, outer.end))
        nodes = [node_type.FromString(payload(src, x)) for x in entries if x.number == 1]
        kept, weights, fused = rewrite(nodes, mode)
        layout = Counter()
        for node in kept:
            emit(graph, 1, node.SerializeToString())
        for field in entries:
            if field.number == 1:
                continue
            if field.number == 5 and weights:
                name, = (payload(src, x).decode() for x in fields(src, field.payload, field.end) if x.number == 8)
                if name in weights:
                    tensor = tensor_type.FromString(payload(src, field))
                    dims = transform_tensor(tensor, weights.pop(name))
                    layout["x".join(map(str, dims))] += 1
                    emit(graph, 5, tensor.SerializeToString())
                    continue
            transfer(src, graph, field.start, field.end)
        if weights:
            raise ValueError("Unresolved static kernel")
        ops = proto()
        ops.opset_import.add(domain=DOMAIN, version=1)
        with destination.open("xb") as target:
            transfer(src, target, 0, outer.start)
            target.write(varint(7 * 8 + 2))
            target.write(varint(graph.tell()))
            graph.seek(0)
            shutil.copyfileobj(graph, target, 1 << 20)
            transfer(src, target, outer.end, limit)
            target.write(ops.SerializeToString())
    return {"affine_rows": fused, "static_filters": dict(layout), "nodes": len(kept),
            "growth_bytes": destination.stat().st_size - source.stat().st_size}


def compile_kernel(stage):
    subprocess.run([
        "clang++", "-std=c++20", "-O3", "-ffp-contract=off", "-dynamiclib",
        "-mmacosx-version-min=15.0", "-framework", "Accelerate", "-isystem", str(stage),
        "-Wl,-install_name,@rpath/synthesis.dylib", "-Wl,-exported_symbol,_RegisterCustomOps",
        str(CPP), "-o", str(stage / "synthesis.dylib"),
    ], stdin=subprocess.DEVNULL, check=True, timeout=90)


def build(destination, modes):
    if destination.exists() or not modes or set(modes) - set(MODES) or len(set(modes)) != len(modes):
        raise ValueError("Choose a new output directory and unique supported modes")
    verified_source()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch)
        stage_headers(stage, HEADERS)
        compile_kernel(stage)
        proto = model_class(stage)
        outputs = stage / "bundles"
        for mode in modes:
            directory = outputs / mode
            directory.mkdir(parents=True)
            target = directory / "kokoro.onnx"
            profile = transform(SOURCE / "kokoro.onnx", target, proto, mode)
            library = directory / "synthesis.dylib"
            os.link(stage / "synthesis.dylib", library)
            metrics = {"mode": mode, "graph_sha256": digest(target), "library_sha256": digest(library),
                       "source_sha256": digest(CPP), "control": CONTROL, **profile}
            (directory / "manifest.json").write_text(json.dumps(metrics, sort_keys=True, indent=2) + "\n")
        outputs.rename(destination)
