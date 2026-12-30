from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import torch

from .causal_frontend import CausalSpeechStem
from .gated_stream import GatedSpeech
from .gated_wave import GatedContext, Geometry
from .voice_directions import TAPS, Selection

LAYERS = {"gated": (4, 8, 16), "late": (8, 12, 16), "pair": (8, 16, 24)}
FULL = Geometry(taps=TAPS)


def skeleton(arm: str, shape: Geometry = FULL) -> GatedSpeech:
    if arm not in LAYERS or shape.taps != TAPS:
        raise ValueError("Unknown waveform profile or model geometry")
    if arm != "pair":
        shape = replace(shape, taps=Geometry().taps)
    model = GatedSpeech(
        CausalSpeechStem(), GatedContext(shape, causal=True), LAYERS[arm]
    )
    if arm == "pair":
        model.context = Selection(model.context.trunk)
    return model.requires_grad_(False).eval()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        if (
            type(value) is not torch.Tensor
            or value.device.type != "cpu"
            or value.dtype != torch.float32
            or value.layout != torch.strided
            or not value.is_contiguous()
            or not torch.isfinite(value).all().item()
        ):
            raise ValueError(f"Invalid mapped tensor {name}")
        h.update(
            json.dumps(
                [name, list(value.shape), str(value.dtype)], separators=(",", ":")
            ).encode("ascii")
        )
        h.update(memoryview(value.detach().numpy()).cast("B"))
    return h.hexdigest()


def _matching(state, model):
    template = model.state_dict()
    if not template.keys() <= state.keys() or any(
        type(state[name]) is not torch.Tensor
        or state[name].shape != value.shape
        or state[name].dtype != value.dtype
        for name, value in template.items()
    ):
        raise ValueError("Invalid listener parameter schema")
    return {key: state[key] for key in template}


def _checkpoints(state, shape):
    with torch.device("meta"):
        whole = skeleton("pair", shape)
        prefix = skeleton("gated", shape)
    if type(state) is not dict or len(state) != len(whole.state_dict()):
        raise ValueError("Expected the complete merged waveform state")
    full = _matching(state, whole)
    short = _matching(full, prefix)
    if any(
        not name.startswith(tuple(f"context.trunk.blocks.{i}." for i in range(16, 24)))
        for name in full.keys() - short.keys()
    ):
        raise ValueError("Unexpected parameters outside shared lower blocks")
    return {"full": identity(full), "prefix": identity(short)}


def export(path: Path, speech: GatedSpeech):
    if (
        not isinstance(speech.context, Selection)
        or speech.layers != LAYERS["pair"]
        or speech.training
    ):
        raise ValueError("Expected the frozen 24-layer directional model")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    state = {name: value.contiguous() for name, value in speech.state_dict().items()}
    receipt = _checkpoints(state, speech.context.shape)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".merged-", suffix=".pt"
    ) as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())
        receipt.update(bytes=file.tell(), sha256=digest(Path(file.name)))
        os.link(file.name, path)
    return receipt


def _file_version(info: os.stat_result):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def load(path: Path, receipt, arm: str, shape: Geometry = FULL) -> GatedSpeech:
    with torch.device("meta"):
        speech = skeleton(arm, shape)
    before = path.stat()
    if (
        path.is_symlink()
        or not path.is_file()
        or before.st_size != receipt["bytes"]
        or digest(path) != receipt["sha256"]
    ):
        raise ValueError("Mapped file integrity failure")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    expected = _checkpoints(state, shape)
    if receipt != expected | {
        "bytes": before.st_size,
        "sha256": receipt["sha256"],
    } or _file_version(before) != _file_version(path.stat()):
        raise ValueError("Mapped weight identity failure")
    speech.load_state_dict(_matching(state, speech), strict=True, assign=True)
    return speech.requires_grad_(False).eval()
