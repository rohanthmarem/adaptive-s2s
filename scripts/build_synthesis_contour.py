from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from build_synthesis_cpu import MODEL_HASH, ROOT, model_class, stage_headers

sys.path.insert(0, str(ROOT / "src"))

from inkling_duplex.synthesis_contour import PITCH_INPUT

PROFILE = (1.0, 1.0, 0.7, 0.3, 0.0, 0.0, 0.0)
MIN_PITCH_HZ = 55.0
PREFIX = "/opening_pitch/"


def add_contour(graph):
    curves = [(i, n) for i, n in enumerate(graph.node) if n.name == "/decoder/decoder/Unsqueeze"]
    if len(curves) != 1 or any(item.name == PITCH_INPUT for item in graph.input):
        raise ValueError("Expected an unmodified Kokoro pitch path")
    index, curve = curves[0]
    original, = curve.output
    targets = [n.name for n in graph.node if original in n.input]
    if curve.op_type != "Unsqueeze" or sorted(targets) != [
        "/decoder/decoder/F0_conv/Conv", "/decoder/decoder/generator/f0_upsamp/Resize",
    ]:
        raise ValueError("Expected the shared pitch input of the decoder and excitation generator")
    spec = graph.input.add(name=PITCH_INPUT).type.tensor_type
    spec.elem_type = 1
    spec.shape.dim.add(dim_value=1)
    graph.initializer.add(name=PREFIX + "profile", data_type=1, dims=[1, 1, len(PROFILE)], float_data=PROFILE)
    graph.initializer.add(name=PREFIX + "octave", data_type=1, float_data=[math.log(2) / 12])
    graph.initializer.add(name=PREFIX + "floor", data_type=1, float_data=[MIN_PITCH_HZ])
    raw = PREFIX + "unmodified"
    curve.output[0] = raw
    nodes = []

    def op(kind, name, *inputs, **attrs):
        node = type(curve)(name=PREFIX + name, op_type=kind, input=inputs, output=[PREFIX + name])
        for attr, value in attrs.items():
            node.attribute.add(name=attr, type=3, s=value.encode())
        nodes.append(node)
        return node.output[0]

    shape = op("Shape", "shape", raw)
    envelope = op(
        "Resize", "envelope", PREFIX + "profile", "", "", shape,
        mode="linear", coordinate_transformation_mode="align_corners",
    )
    offset = op("Mul", "semitones", envelope, PITCH_INPUT)
    scale = op("Exp", "ratio", op("Mul", "log_ratio", offset, PREFIX + "octave"))
    shifted = op("Mul", "shifted", raw, scale)
    active = op("Greater", "active", raw, PREFIX + "floor")
    op("Where", "pitch", active, shifted, raw)
    nodes[-1].output[0] = original
    for node in reversed(nodes):
        graph.node.insert(index + 1, node)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(source: Path, destination: Path, headers: Path | None):
    if destination.exists():
        raise ValueError(f"Choose a new output directory, keeping the original bundle intact: {destination}")
    manifest = json.loads((source / "manifest.json").read_text())
    if (
        manifest.get("kokoro_sha256") != MODEL_HASH or manifest.get("blocks") != 48
        or manifest.get("stft_parts") != 8 or (source / "contour.json").exists()
        or digest(source / "kokoro.onnx") != manifest.get("graph_sha256")
        or digest(source / "synthesis.dylib") != manifest.get("library_sha256")
    ):
        raise ValueError("Expected the verified bundle produced by build_synthesis_cpu.py")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch)
        if not find_spec("onnx"):
            if headers is None:
                raise RuntimeError("Install onnx or supply the pinned ONNX headers with --headers")
            stage_headers(stage, headers)
        model = model_class(stage).FromString((source / "kokoro.onnx").read_bytes())
        add_contour(model.graph)
        output = stage / "bundle"
        output.mkdir()
        graph = output / "kokoro.onnx"
        graph.write_bytes(model.SerializeToString())
        del model
        shutil.copy2(source / "synthesis.dylib", output / "synthesis.dylib")
        contour = dict(
            input=PITCH_INPUT, profile=PROFILE, min_pitch_hz=MIN_PITCH_HZ,
            source_graph_sha256=manifest["graph_sha256"],
        )
        manifest["graph_sha256"] = digest(graph)
        for name, metadata in (("manifest", manifest), ("contour", contour)):
            (output / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        output.rename(destination)


def main():
    parser = argparse.ArgumentParser(description="Add a reversible pitch contour to a separate Kokoro CPU bundle")
    parser.add_argument("--source", type=Path, default=ROOT / "out/synthesis/accelerate")
    parser.add_argument("--out", type=Path, default=ROOT / "out/synthesis/contour")
    parser.add_argument("--headers", type=Path, help="Pinned offline headers used by build_synthesis_cpu.py")
    args = parser.parse_args()
    build(args.source, args.out, args.headers)
    print(f"INKLING_KOKORO_CPU={args.out.resolve()}")


if __name__ == "__main__":
    main()
