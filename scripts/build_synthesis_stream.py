from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from build_synthesis_cpu import HEADERS, model_class
from spoken_reasoning import GRAPH, KERNELS, ROOT, digest

SOURCE = ROOT / "out/synthesis/accelerate"
OUT = ROOT / "out/synthesis/streaming"
GENERATOR = "/decoder/decoder/generator/"
FEATURES = GENERATOR + "LeakyRelu_output_0"
SOURCE_WAVE = GENERATOR + "Reshape_3_output_0"
DURATIONS = "/encoder/Gather_output_0"
SEAMS = {
    FEATURES: (1, (1, 512, "frames")),
    SOURCE_WAVE: (1, (1, "padded_samples")),
    DURATIONS: (7, ("sequence_length",)),
}


def dependencies(graph, targets, inputs):
    needed = set(targets)
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            needed.difference_update(node.output)
            needed.update(x for x in node.input if x and x not in inputs)
            yield node
    unknown = needed - {x.name for x in graph.initializer}
    if unknown:
        raise ValueError(f"Undeclared graph inputs {sorted(unknown)}")


def declare(values, name):
    element, dimensions = SEAMS[name]
    tensor = values.add(name=name).type.tensor_type
    tensor.elem_type = element
    for dim in dimensions:
        axis = tensor.shape.dim.add()
        if isinstance(dim, int):
            axis.dim_value = dim
        else:
            axis.dim_param = dim


def write_stages(model, path):
    graph = model.graph
    inputs = {x.name for x in graph.input}
    if inputs != {"tokens", "style", "speed"} or [x.name for x in graph.output] != ["audio"]:
        raise ValueError("Unexpected Kokoro interface")
    decoder_nodes = list(dependencies(graph, ["audio"], {FEATURES, SOURCE_WAVE, "style"}))[::-1]
    encoder_nodes = list(dependencies(graph, SEAMS.keys(), inputs))
    encoder_ids = {node.name for node in encoder_nodes}
    decoder_ids = {node.name for node in decoder_nodes}
    if len(encoder_ids | decoder_ids) != len(graph.node) or encoder_ids & decoder_ids != {"/decoder/Slice"}:
        raise ValueError("Kokoro does not partition at the requested generator inputs")
    decoder = type(model)(ir_version=model.ir_version, opset_import=model.opset_import)
    vocoder = decoder.graph
    vocoder.name = "kokoro_generator"
    vocoder.node.extend(decoder_nodes)
    vocoder.input.extend(x for x in graph.input if x.name == "style")
    for name in (FEATURES, SOURCE_WAVE):
        declare(vocoder.input, name)
    vocoder.output.extend(graph.output)
    weights = {s for node in decoder_nodes for s in node.input}
    vocoder.initializer.extend(x for x in graph.initializer if x.name in weights)
    (path / "vocoder.onnx").write_bytes(decoder.SerializeToString())
    del decoder, vocoder, decoder_nodes
    weights = {s for node in encoder_nodes for s in node.input}
    del graph.output[:]
    for name in SEAMS:
        declare(graph.output, name)
    for items, required in ((graph.node, encoder_ids), (graph.initializer, weights)):
        for index in reversed(range(len(items))):
            if items[index].name not in required:
                del items[index]
    graph.name = "kokoro_utterance"
    (path / "utterance.onnx").write_bytes(model.SerializeToString())
    return {"utterance_nodes": len(encoder_ids), "vocoder_nodes": len(decoder_ids)}


def build(source=SOURCE, destination=OUT / "bundle", schema=ROOT / "out/synthesis/native/onnx.proto"):
    if digest(source / "kokoro.onnx") != GRAPH or digest(source / "synthesis.dylib") != KERNELS:
        raise ValueError("Expected the measured Accelerate Kokoro v1.0 CPU bundle")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as directory:
        stage = Path(directory)
        if schema.is_file():
            if digest(schema) != HEADERS["onnx.proto"]:
                raise ValueError("Unexpected ONNX schema")
            shutil.copyfile(schema, stage / "onnx.proto")
        model = model_class(stage).FromString((source / "kokoro.onnx").read_bytes())
        metadata = write_stages(model, stage)
        del model
        files = ("utterance.onnx", "vocoder.onnx")
        metadata.update(input_sha256=GRAPH, kernel_sha256=KERNELS, files={f: digest(stage / f) for f in files})
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for name in (*files, "manifest.json"):
            (stage / name).replace(destination / name)
        print(json.dumps(metadata))


if __name__ == "__main__":
    build()
