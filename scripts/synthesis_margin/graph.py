from __future__ import annotations

import json
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from scripts.build_synthesis_cpu import model_class, stage_headers
from scripts.synthesis_fast import bundle
from scripts.synthesis_fast.study import persist

from .plan import CPU_THREADS, FUSED, STAGES, STAGE_HASHES, digest

DOMAIN = "adaptive.margin"
EDGE = "context_omission"
CPP = Path(__file__).with_name("normalization.cpp")
FEATURES = "/decoder/decoder/generator/LeakyRelu_output_0"
SOURCE_WAVE = "/decoder/decoder/generator/Reshape_3_output_0"


def normalization(feature, producers, tensors):
    interior = set()

    def inputs(value, kind):
        node = producers[value]
        if node.op_type != kind or node.domain:
            raise ValueError(f"Expected {kind} at {value}")
        interior.add(node.name)
        return tuple(node.input)

    def reduction(value):
        signal, *arguments = inputs(value, "ReduceMean")
        attributes = {attribute.name: attribute for attribute in producers[value].attribute}
        if "keepdims" in attributes and attributes["keepdims"].i != 1:
            raise ValueError("Reduction removed the time axis")
        if arguments:
            axis, = arguments
            tensor = tensors[axis]
            if tensor.data_type != 7:
                raise ValueError("Expected int64 axes")
            axes = tuple(tensor.int64_data) or struct.unpack("<q", tensor.raw_data)
        else:
            axes = tuple(attributes["axes"].ints)
        if axes not in ((2,), (-1,)):
            raise ValueError(f"Unexpected reduction axes {axes}")
        return signal

    centered, std = inputs(feature, "Div")
    source, mean = inputs(centered, "Sub")
    stabilized, = inputs(std, "Sqrt")
    variance, epsilon = inputs(stabilized, "Add")
    if variance in tensors:
        variance, epsilon = epsilon, variance
    squared = reduction(variance)
    if producers[squared].op_type == "Pow":
        operand, power = inputs(squared, "Pow")
        exponent = tensors[power]
        if exponent.data_type != 1 or (tuple(exponent.float_data) or struct.unpack("<f", exponent.raw_data)) != (2.0,):
            raise ValueError("Expected square")
        pair = operand, operand
    else:
        pair = inputs(squared, "Mul")
    if reduction(mean) != source or pair != (centered, centered):
        raise ValueError("Expected mean and centered population variance")
    if tensors[epsilon].data_type != 1:
        raise ValueError("Expected float32 stabilization")
    return source, epsilon, interior


def fuse(model):
    graph = model.graph
    if {x.name for x in graph.input} != {FEATURES, SOURCE_WAVE, "style"}:
        raise ValueError("Unexpected full-context handoff")
    nodes = list(graph.node)
    tensors = {x.name: x for x in graph.initializer}
    producers = {pin: n for n in nodes for pin in n.output}
    uses = Counter(pin for n in nodes for pin in n.input)
    removed = set()
    normalizers = set()
    replaced = 0
    for n in nodes:
        if n.domain != "adaptive.speech" or n.op_type != "SpeechSnake":
            continue
        (feature, gamma, beta, alpha, inverse), affine = bundle.affine_inputs(n, producers, uses)
        signal, epsilon, operations = normalization(feature, producers, tensors)
        removed.update(operations | affine)
        normalizers.add(feature)
        n.domain, n.op_type = DOMAIN, "SpeechContext"
        n.input[:] = [signal, gamma, beta, alpha, inverse, epsilon, EDGE]
        replaced += 1
    if replaced != 48 or len(normalizers) not in (44, 48):
        raise ValueError(f"Unexpected coverage {replaced} activations and {len(normalizers)} normalizers")
    live = {v for n in nodes if n.name not in removed for v in n.input} | {x.name for x in graph.output}
    if any(out in live for n in nodes if n.name in removed for out in n.output):
        raise ValueError("A shared activation still has live consumers")
    for i in reversed(range(len(nodes))):
        if nodes[i].name in removed:
            del graph.node[i]
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name not in live:
            del graph.initializer[i]
    model.opset_import.add(domain=DOMAIN, version=1)
    edge = graph.input.add(name=EDGE).type.tensor_type
    edge.elem_type = 7
    edge.shape.dim.add(dim_value=2)
    return dict(activations=replaced, normalizers=len(normalizers), nodes_before=len(nodes), nodes_after=len(graph.node))


def build(work):
    destination = work / "bundles"
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        stage = Path(scratch)
        stage_headers(stage, bundle.HEADERS)
        bundles = stage / "assembled"
        bundle.build(bundles, ("fused",))
        if digest(bundles / "fused/kokoro.onnx") != FUSED:
            raise ValueError("Prior measured graph failed identity check")
        for name, expected in STAGE_HASHES.items():
            if digest(STAGES / name) != expected:
                raise ValueError(f"Changed synthesis stage {name}")
        directory = bundles / "margin"
        directory.mkdir()
        library = directory / "synthesis.dylib"
        subprocess.run([
            "clang++", "-std=c++20", "-O3", "-ffp-contract=off", "-dynamiclib",
            "-mmacosx-version-min=15.0", "-framework", "Accelerate", "-isystem", str(stage),
            "-Wl,-install_name,@rpath/synthesis.dylib", "-Wl,-exported_symbol,_RegisterCustomOps",
            str(CPP), "-o", str(library),
        ], check=True, timeout=80, stdin=subprocess.DEVNULL)
        proto = model_class(stage)
        model = proto.FromString((STAGES / "vocoder.onnx").read_bytes())
        graph = fuse(model)
        (directory / "vocoder.onnx").write_bytes(model.SerializeToString())
        del model
        tested = probe(proto, library)
        artifacts = {name: digest(bundles / name) for name in (
            "fused/kokoro.onnx", "fused/synthesis.dylib", "margin/vocoder.onnx", "margin/synthesis.dylib",
        )}
        persist(bundles / "verified.json", dict(artifacts=artifacts, kernel=tested, rewrite=graph,
                                                  source_sha256=digest(CPP)))
        bundles.rename(destination)


def verify(work):
    bundle.verified_source()
    directory = work / "bundles"
    recorded = json.loads((directory / "verified.json").read_text())
    if recorded["source_sha256"] != digest(CPP) or recorded["artifacts"]["fused/kokoro.onnx"] != FUSED:
        raise ValueError("Changed native operators")
    for root, files in ((STAGES, STAGE_HASHES), (directory, recorded["artifacts"])):
        if any(digest(root / key) != checksum for key, checksum in files.items()):
            raise ValueError("Changed accelerator artifacts")


def session(graph, library):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.register_custom_ops_library(str(library))
    source = graph if isinstance(graph, bytes) else str(graph)
    return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])


def probe(proto, library):
    import numpy as np

    model = proto(ir_version=9)
    model.opset_import.add(domain="", version=20)
    model.opset_import.add(domain=DOMAIN, version=1)
    graph = model.graph
    graph.name = "omitted_context_probe"
    features = [1, "channels", "time"]
    params = [1, "channels", 1]
    dims = {"x": features, "gamma": params, "beta": params, "alpha": params,
            "inverse": params, "epsilon": [1], EDGE: [2]}
    for key, shape in [*dims.items(), ("output", features)]:
        field = graph.output if key == "output" else graph.input
        tensor = field.add(name=key).type.tensor_type
        tensor.elem_type = 7 if key == EDGE else 1
        for item in shape:
            if isinstance(item, int):
                tensor.shape.dim.add(dim_value=item)
            else:
                tensor.shape.dim.add(dim_param=item)
    graph.node.add(name="probe", domain=DOMAIN, op_type="SpeechContext", input=list(dims), output=["output"])
    operator = session(model.SerializeToString(), library)
    rng = np.random.default_rng(749)
    tested, worst = 0, 0
    for channels, factor in ((256, 10), (128, 60)):
        shape = (1, channels, 1)
        gamma = rng.uniform(0.2, 1.5, shape).astype("f")
        beta = rng.uniform(-1, 1, shape).astype("f")
        alpha = rng.uniform(0.2, 1.5, shape).astype("f")
        for frames in (13, 96):
            samples = rng.standard_normal((1, channels, frames * factor + int(channels == 128)), dtype=np.float32)
            for h, t in ((0, 0), (22, 16), (17, 7), (0, 13)):
                feeds = dict(x=samples, gamma=gamma, beta=beta, alpha=alpha, inverse=1 / alpha,
                             epsilon=np.array([1e-5], dtype="f"))
                feeds[EDGE] = np.array([h, t], dtype=np.int64)
                actual, = operator.run(None, feeds)
                near = samples[..., factor:3 * factor]
                far = samples[..., -3 * factor:-factor]
                full = np.concatenate([samples, samples, *([near] * h), *([far] * t)], axis=-1).astype("d")
                mean = np.mean(full, axis=-1, keepdims=True)
                variance = np.var(full, axis=-1, keepdims=True)
                normalized = (samples - mean) / np.sqrt(variance + 1e-5)
                shifted = gamma * normalized + beta
                target = shifted + np.sin(alpha * shifted)**2 / alpha
                error = float(np.max(np.abs(actual - target)))
                if not np.isfinite(error) or error > 5e-5:
                    raise ValueError(f"Normalization drift {error=}")
                tested += 1
                worst = max(error, worst)
    return dict(independent_float64_comparisons=tested, max_error=worst)
