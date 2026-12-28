from __future__ import annotations

import re
import subprocess
from collections import Counter
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.build_synthesis_cpu import model_class, stage_headers
from scripts.synthesis_fast.bundle import HEADERS, ROOT, digest

from .study import BASE, HERE, PROPOSAL, persist

GENERATOR = re.compile(r"/decoder/decoder/generator/(noise_res\.[01]|resblocks\.[0-5])/(convs[12]\.[012])/Conv")
DOMAIN = "adaptive.siblings"
DIRECT = ("adaptive.speech", "SpeechConv")
SPECTRAL = ("adaptive.fourier", "SpeechFourier")
LAYERS = PROPOSAL["experiment"]["layer_order"]
BANKS = [group["branches"] for group in PROPOSAL["experiment"]["groups_at_each_depth"]]
LIBRARY = "synthesis.dylib"
VOCODER = "vocoder.onnx"
THRESHOLD = 1921


def renamed(original, output, name):
    signature = "ORT_API_CALL RegisterCustomOps("
    code = original.read_text()
    if code.count(signature) != 1:
        raise ValueError("Expected a single operator registration")
    output.write_text(code.replace(signature, f"ORT_API_CALL {name}("))


def compile_library(destination):
    margin = ROOT / "scripts/synthesis_margin/normalization.cpp"
    fourier = ROOT / "scripts/synthesis_fourier/overlap.cpp"
    with TemporaryDirectory(dir=destination) as scratch:
        stage = Path(scratch)
        stage_headers(stage, HEADERS)
        renamed(margin, stage / "uncropped.inc", "RegisterUncroppedOps")
        renamed(fourier, stage / "fourier.inc", "RegisterFourierOps")
        symbols = ["RegisterCustomOps", "SynthesisGroupStats", "SynthesisGroupEpoch", "SynthesisFourierStats"]
        subprocess.run([
            "clang++", "-std=c++20", "-O3", "-ffp-contract=off", "-dynamiclib",
            "-mmacosx-version-min=15.0", "-framework", "Accelerate", "-isystem", str(stage),
            "-iquote", str(margin.parent), "-Wl,-install_name,@rpath/synthesis.dylib",
            *(f"-Wl,-exported_symbol,_{name}" for name in symbols),
            str(HERE / "groups.cpp"), "-o", str(stage / LIBRARY),
        ], check=True, stdin=subprocess.DEVNULL, timeout=90)
        (stage / LIBRARY).rename(destination / LIBRARY)
    return digest(destination / LIBRARY)


def order(nodes, known):
    producer = {}
    for i, node in enumerate(nodes):
        for name in filter(None, node.output):
            if name in known or name in producer:
                raise ValueError(f"Duplicate output {name}")
            producer[name] = i
    dependencies = {}
    for i, node in enumerate(nodes):
        dependencies[i] = set()
        for name in filter(None, node.input):
            if name not in known:
                if name not in producer:
                    raise ValueError(f"Missing input {name}")
                dependencies[i].add(producer[name])
    try:
        indices = list(TopologicalSorter(dependencies).static_order())
    except CycleError as error:
        raise ValueError("Dependent sibling convolutions") from error
    return [nodes[i] for i in indices]


def check_conv(node, branch, layer, tensors, producers, consumers):
    if len(node.input) != 3 or len(node.output) != 1 or not consumers[node.output[0]]:
        raise ValueError(f"Missing convolution connections in {node.name}")
    x, w, b = node.input
    context = producers.get(x)
    if context is None or (context.domain, context.op_type) != ("adaptive.margin", "SpeechContext"):
        raise ValueError(f"Expected full normalization before {node.name}")
    lower = branch in ("noise_res.0", "resblocks.0", "resblocks.1", "resblocks.2")
    channels = 256 if lower else 128
    taps = {"noise_res.0": 7, "noise_res.1": 11}.get(branch)
    if taps is None:
        taps = (3, 7, 11)[int(branch[-1]) % 3]
    dilation = {"convs1.1": 3, "convs1.2": 5}.get(layer, 1)
    pad = dilation * (taps // 2)
    expected = dict(dilations=[dilation], group=1, kernel_shape=[taps], pads=[pad, pad], strides=[1])
    kind = SPECTRAL if channels == 128 and taps == 11 else DIRECT
    attrs = {a.name: a.i if a.type == 2 else list(a.ints) for a in node.attribute}
    if kind == SPECTRAL:
        expected.update(fourier_layer=attrs["fourier_layer"], fourier_minimum=THRESHOLD)
    if (attrs != expected or (node.domain, node.op_type) != kind or len(attrs) != len(node.attribute)
            or tuple(tensors[w].dims) != (channels, channels, taps) or tuple(tensors[b].dims) != (channels,)
            or any(tensors[key].data_type != 1 for key in (w, b))):
        raise ValueError(f"Unexpected generator configuration in {node.name}")
    return attrs.get("fourier_layer")


def group(peers, index):
    spectral = peers[0]
    if (spectral.domain, spectral.op_type) != SPECTRAL or any((p.domain, p.op_type) != DIRECT for p in peers[1:]):
        raise ValueError("Expected one Fourier lane followed by direct convolutions")
    merged = type(spectral)(
        name=f"full_context_group_{index}", domain=DOMAIN, op_type="Lower" if index < 6 else "Upper",
        input=[name for node in peers for name in node.input], output=[node.output[0] for node in peers],
    )
    for attr in spectral.attribute:
        if attr.name in ("dilations", "fourier_minimum", "fourier_layer"):
            merged.attribute.add().CopyFrom(attr)
    merged.attribute.add(name="group_index", type=2, i=index)
    return merged


def rewrite(model):
    graph = model.graph
    old = list(graph.node)
    tensors = {tensor.name: tensor for tensor in graph.initializer}
    producers = {name: n for n in old for name in n.output if name}
    consumers = Counter(name for n in old for name in n.input)
    known = set(tensors) | {field.name for field in graph.input}
    if any(x.domain == DOMAIN for x in model.opset_import):
        raise ValueError("Already grouped")
    order(old, known)
    calls = {}
    spectral = []
    for node in old:
        if (node.domain, node.op_type) not in (DIRECT, SPECTRAL):
            continue
        match = GENERATOR.fullmatch(node.name)
        if not match or match.groups() in calls:
            raise ValueError(f"Unexpected convolution {node.name}")
        branch, layer = match.groups()
        number = check_conv(node, branch, layer, tensors, producers, consumers)
        if number is not None:
            spectral.append(number)
        calls[branch, layer] = node
    branches = {"noise_res.0", *(branch for bank in BANKS for branch in bank)}
    if set(calls) != {(b, layer) for b in branches for layer in LAYERS} or sorted(spectral) != list(range(12)):
        raise ValueError("Incomplete generator")
    grouped = []
    removed = set()
    for bank in BANKS:
        for layer in LAYERS:
            peers = [calls[branch, layer] for branch in [bank[-1], *bank[:-1]]]
            grouped.append(group(peers, len(grouped)))
            removed.update(n.name for n in peers)
    remaining = [n for n in old if n.name not in removed]
    updated = order(remaining + grouped, known)
    if (len(removed) != 42 or len(grouped) != 12 or len(old) - len(updated) != 30
            or Counter(name for n in updated for name in n.input) != consumers
            or set(producers) != {name for n in updated for name in n.output if name}):
        raise ValueError("Graph connectivity changed")
    del graph.node[:]
    graph.node.extend(updated)
    model.opset_import.add(domain=DOMAIN, version=1)
    return dict(nodes_before=len(old), nodes_after=len(updated), operators=len(calls),
                grouped=len(removed), groups=[list(n.output) for n in grouped])


def build(destination):
    from inkling_duplex.synthesis_fourier import MANIFEST, SPLIT, VOICES, VOICE_HASH, verify_asset, verify_primary

    verify_asset(BASE / MANIFEST, PROPOSAL["manifest_sha256_from_existing_receipt"])
    verify_primary(BASE / MANIFEST, BASE / VOICES)
    library = compile_library(destination)
    with TemporaryDirectory(dir=destination) as scratch:
        stage = Path(scratch)
        stage_headers(stage, HEADERS)
        proto = model_class(stage)
        model = proto.FromString((BASE / VOCODER).read_bytes())
        audit = rewrite(model)
        (destination / VOCODER).write_bytes(model.SerializeToString())
    files = {VOCODER: digest(destination / VOCODER), LIBRARY: library,
             "utterance.onnx": SPLIT["utterance.onnx"], VOICES: VOICE_HASH}
    receipt = destination / "grouped.json"
    persist(receipt, dict(files=files, installed=PROPOSAL["manifest_sha256_from_existing_receipt"]))
    return dict(files=files, manifest=digest(receipt), topology=audit)
