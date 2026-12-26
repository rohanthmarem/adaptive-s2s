from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import struct
import subprocess
import tempfile
from collections import Counter
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path.home() / ".cache/adaptive-s2s/kokoro/kokoro-v1.0.onnx"
MODEL_HASH = "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5"
STFT_PARTS = 8
ORT = "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.32.0/include/onnxruntime/core/session/"
SCHEMA = "https://raw.githubusercontent.com/onnx/onnx/v1.19.1/onnx/onnx.proto3"
HEADERS = {
    "onnxruntime_c_api.h": "4a8df643e1667147db6a9de16570aac452cc17fb2423984530c964363d6ff5f8",
    "onnxruntime_cxx_api.h": "ff6d027e767d8249942c075789aedbb0a2bbeef826cb87064a276c5abf4fa265",
    "onnxruntime_cxx_inline.h": "58f9c4ca7a329fc398743fde87bfa16d3f768f0de6c30fca5532c2787a9dbeb0",
    "onnxruntime_ep_c_api.h": "7ca769301114baeb8cb7e0aed901b44a0b3726079fd908daada68fb47bd33bb2",
    "onnxruntime_error_code.h": "5ce3b054e798eced8d14f5b86e98692fd33470463f96194ce0700a2d53dd8721",
    "onnxruntime_float16.h": "88b242845d25981633a0bbd1c148e273cf8bfb016ea3f57c4af41a06530f72b0",
    "onnxruntime_lite_custom_op.h": "5ac84897a95ee5fa5b5bbbeb84dd51f0768e83b293716b147f114e63b28fdf85",
    "onnx.proto": "c2a24681ba16a6af3eca7ac70c657fb1e3a9598506b6dc98501a77ba0e5ff2bc",
}


def stage_headers(directory, offline):
    for name, expected in HEADERS.items():
        if offline is None:
            with urlopen(SCHEMA if name == "onnx.proto" else ORT + name, timeout=8) as response:
                data = response.read(650_000)
        else:
            data = (offline / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected contents of {name}")
        (directory / name).write_bytes(data)


def model_class(directory):
    if find_spec("onnx"):
        from onnx import ModelProto

        return ModelProto
    try:
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    except ImportError:
        raise RuntimeError("Install onnx or provide protobuf and protoc to read the ONNX graph") from None

    torch = find_spec("torch")
    bundled = Path(torch.origin).parent / "bin/protoc" if torch else None
    compiler = bundled if bundled and bundled.is_file() else shutil.which("protoc")
    if compiler is None:
        raise RuntimeError("Install onnx or provide a working protoc to read the ONNX graph")
    subprocess.run([compiler, "--descriptor_set_out=model.pb", "onnx.proto"], cwd=directory, check=True)
    schema = descriptor_pb2.FileDescriptorSet.FromString((directory / "model.pb").read_bytes())
    pool = descriptor_pool.DescriptorPool()
    pool.Add(schema.file[0])
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("onnx.ModelProto"))


def replace_vocoder(model):
    graph = model.graph
    producers = {name: n for n in graph.node for name in n.output}
    uses = Counter(name for n in graph.node for name in n.input)
    tensors = {w.name: w for w in graph.initializer}
    remove = set()
    replaced = 0
    for conv in graph.node:
        if conv.op_type != "Conv" or "/generator/" not in conv.name or len(conv.input) != 3:
            continue
        dims = tuple(tensors[conv.input[1]].dims)
        if len(dims) != 3 or dims[0] not in (128, 256) or dims[0] != dims[1] or dims[2] not in (3, 7, 11):
            continue
        channels, _, taps = dims
        attrs = {a.name: a.i if a.type == 2 else tuple(a.ints) for a in conv.attribute}
        dilation, = attrs["dilations"]
        pad = dilation * (taps // 2)
        expected = dict(dilations=(dilation,), group=1, kernel_shape=(taps,), pads=(pad, pad), strides=(1,))
        if attrs != expected or dilation not in (1, 3, 5) or list(tensors[conv.input[2]].dims) != [channels]:
            raise ValueError(f"Unsupported convolution in {conv.name}")
        add = producers[conv.input[0]]
        scale = producers[add.input[1]]
        square = producers[scale.input[1]]
        sine = producers[square.input[0]]
        mul = producers[sine.input[0]]
        interior = (mul, sine, square, scale)
        if (
            [n.op_type for n in (*interior, add)] != ["Mul", "Sin", "Pow", "Mul", "Add"]
            or any(uses[n.output[0]] != 1 for n in interior)
            or mul.input[1] != add.input[0]
            or tensors[square.input[1]].raw_data != struct.pack("<f", 2)
            or any(list(tensors[name].dims) != [1, channels, 1] for name in (mul.input[0], scale.input[0]))
        ):
            raise ValueError(f"Unsupported Snake activation before {conv.name}")
        remove.update(n.name for n in interior)
        add.input[:] = [add.input[0], mul.input[0], scale.input[0]]
        add.op_type, conv.op_type = "SpeechSnake", "SpeechConv"
        add.domain = conv.domain = "adaptive.speech"
        replaced += 1
    if replaced != 48 or len(remove) != 192:
        raise ValueError(f"Expected 48 vocoder blocks, found {replaced}")
    for index in reversed(range(len(graph.node))):
        if graph.node[index].name in remove:
            del graph.node[index]
    model.opset_import.add(domain="adaptive.speech", version=1)
    return replaced


def partition_stft(model):
    graph = model.graph
    (index, transform), = [(i, node) for i, node in enumerate(graph.node) if node.op_type == "STFT"]
    signal, hop, window, length = transform.input
    prefix = transform.name + "/part/"
    nodes = []

    def vector(name, value):
        key = prefix + name
        graph.initializer.add(name=key, dims=[1], data_type=7, int64_data=[value])
        return key

    def operation(kind, *inputs, **attrs):
        key = prefix + str(len(nodes))
        node = type(transform)(name=key, op_type=kind, input=inputs, output=[key])
        for name, value in attrs.items():
            node.attribute.add(name=name, type=2, i=value)
        nodes.append(node)
        return key

    samples = operation("Shape", signal, start=1, end=2)
    available = operation("Sub", samples, length)
    denominator = operation("Mul", hop, vector("count", STFT_PARTS))
    width = operation("Mul", operation("Div", available, denominator), hop)
    start = zero = vector("zero", 0)
    axis = vector("axis", 1)
    last = vector("last", -1)
    outputs = []
    for _ in range(STFT_PARTS - 1):
        stop = operation("Add", start, width)
        end_with_overlap = operation("Add", stop, length)
        part = operation("Slice", signal, start, end_with_overlap, axis)
        spectrum = operation("STFT", part, hop, window, length, onesided=1)
        outputs.append(operation("Slice", spectrum, zero, last, axis))
        start = stop
    tail = operation("Slice", signal, start, samples, axis)
    outputs.append(operation("STFT", tail, hop, window, length, onesided=1))
    operation("Concat", *outputs, axis=1)
    nodes[-1].output[0] = transform.output[0]
    del graph.node[index]
    for node in reversed(nodes):
        graph.node.insert(index, node)


def build(model_path, destination, headers):
    source = Path(__file__).with_name("synthesis_cpu.cpp").resolve()
    data = model_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_HASH:
        raise ValueError("Expected the unmodified float32 Kokoro v1.0 model from s2s fetch-models")
    destination.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        stage = Path(scratch)
        stage_headers(stage, headers)
        model = model_class(stage).FromString(data)
        del data
        blocks = replace_vocoder(model)
        partition_stft(model)
        graph = stage / "kokoro.onnx"
        graph.write_bytes(model.SerializeToString())
        del model
        library = stage / "synthesis.dylib"
        subprocess.run([
            "clang++", "-std=c++20", "-O3", "-ffp-contract=off", "-dynamiclib",
            "-mmacosx-version-min=15.0", "-framework", "Accelerate", "-isystem", stage,
            "-Wl,-install_name,@rpath/synthesis.dylib", "-Wl,-exported_symbol,_RegisterCustomOps",
            source, "-o", library,
        ], check=True)
        with graph.open("rb") as stream:
            graph_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = dict(
            kokoro_sha256=MODEL_HASH, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            graph_sha256=graph_hash, library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
            cpu=platform.machine(), runtime=version("onnxruntime"), blocks=blocks, stft_parts=STFT_PARTS,
        )
        manifest_file = stage / "manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
        for artifact in (library, graph, manifest_file):
            artifact.replace(destination / artifact.name)
    print(f"INKLING_KOKORO_CPU={destination.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Build an optional Apple CPU bundle from cached Kokoro v1.0 weights")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "out/synthesis/accelerate")
    parser.add_argument("--headers", type=Path, help="Offline directory containing the pinned ORT headers and onnx.proto")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64" or int(platform.mac_ver()[0].split(".")[0]) < 15:
        parser.error("Apple silicon and macOS 15 or newer required")
    if tuple(map(int, version("onnxruntime").split(".")[:2])) < (1, 32):
        parser.error("ONNX Runtime 1.32 or newer required")
    if not args.model.is_file():
        parser.error(f"Missing {args.model}, run s2s fetch-models")
    build(args.model, args.out, args.headers)


if __name__ == "__main__":
    main()
