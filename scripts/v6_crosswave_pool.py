from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

KEYS = ("xr8", "xr15", "xr18", "x8", "x12", "x15", "x18")
TAPS = (8, 12, 15, 18)
MAX_ROWS = 128
MAX_FRAMES = 1024
MAX_BATCH = 6
CHECKS = ("mask", "future", "padding", "replay", "pool_replay")
DIGESTS = ("input_sha", "output_sha", "states_sha")


def identifier(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _update(digest, key, array):
    digest.update(f"{key}:{array.dtype.str}:{array.shape}:".encode("ascii"))
    digest.update(np.ascontiguousarray(array).view(np.uint8))


def fingerprint(values):
    digest = hashlib.sha256()
    for key in sorted(values):
        _update(digest, key, values[key])
    return digest.hexdigest()


def _rows(rows):
    if type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError("Expected 1 to 128 clips")


def _structure(obj, keys):
    if not isinstance(obj, Mapping) or len(obj) != len(keys) or set(obj) != set(keys):
        raise ValueError("Unexpected XLS-R export fields")


def _array(data, dtype, shape):
    if (
        not isinstance(data, np.ndarray)
        or data.dtype != dtype
        or data.shape != shape
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"Expected a finite {dtype} array of shape {shape}")


def check_packet(packet, stem=512):
    _structure(packet, ("frames", "lengths"))
    lengths = packet["lengths"]
    if not isinstance(lengths, np.ndarray) or lengths.ndim != 1 or lengths.dtype != np.int64:
        raise ValueError("Expected int64 frame counts")
    _rows(len(lengths))
    if np.any((lengths < 4) | (lengths > MAX_FRAMES) | (lengths % 4 != 0)):
        raise ValueError("Expected 1 to 256 complete ticks per clip")
    _array(packet["frames"], np.float16, (int(lengths.sum()), stem))
    return lengths


def _validate(values, rows, width):
    _rows(rows)
    _structure(values, KEYS)
    for value in values.values():
        _array(value, np.float32, (rows, width * 2))


def validate(values, rows):
    _validate(values, rows, 1280)


def batches(lengths):
    indices = []
    for row in np.argsort(lengths, kind="stable"):
        if indices and (
            len(indices) == MAX_BATCH or (len(indices) + 1) * lengths[row] > MAX_FRAMES
        ):
            yield indices
            indices = []
        indices.append(int(row))
    if indices:
        yield indices


def prefix(lengths):
    return np.maximum(4, lengths // 8 * 4)


def _counts(lengths):
    groups = list(batches(lengths))
    padded = sum(len(g) * int(lengths[g[-1]]) for g in groups)
    one = int(np.sum(lengths == 4))
    return {
        "rows": len(lengths),
        "frames": int(lengths.sum()),
        "batches": len(groups),
        "padding_frames": padded - int(lengths.sum()),
        "one_tick_rows": one,
        "future_rows": len(lengths) - one,
        "prefix_frames": int(prefix(lengths).sum()),
    }


def verify(evidence, rows, total_frames, values=None, packet=None):
    _rows(rows)
    counts = (
        "rows", "frames", "batches", "padding_frames", "one_tick_rows", "future_rows", "prefix_frames"
    )
    _structure(evidence, (*counts, *CHECKS, *DIGESTS))
    if (
        any(type(evidence[key]) is not int or evidence[key] < 0 for key in counts)
        or any(evidence[key] is not True for key in CHECKS)
        or not all(identifier(evidence[key]) for key in DIGESTS)
        or evidence["rows"] != rows
        or type(total_frames) is not int
        or evidence["frames"] != total_frames
    ):
        raise ValueError("Missing or invalid XLS-R packet evidence")
    count = evidence["batches"]
    one = evidence["one_tick_rows"]
    others = evidence["future_rows"]
    kept = evidence["prefix_frames"]
    pad = evidence["padding_frames"]
    if (
        not count <= rows <= MAX_BATCH * count
        or others + one != rows
        or any(x % 4 for x in (pad, kept, total_frames))
        or not 4 * one + 8 * others <= total_frames <= 4 * one + MAX_FRAMES * others
        or total_frames + pad > MAX_FRAMES * count
        or not 4 * rows <= kept <= total_frames
        or not 0 <= total_frames + 4 * one - 2 * kept <= 4 * others
    ):
        raise ValueError("Impossible XLS-R replay or perturbation counts")
    if values is not None:
        validate(values, rows)
        if fingerprint(values) != evidence["output_sha"]:
            raise ValueError("XLS-R pooled bytes changed")
    if packet is not None:
        expected = _counts(check_packet(packet))
        if (
            any(evidence[k] != v for k, v in expected.items())
            or fingerprint(packet) != evidence["input_sha"]
        ):
            raise ValueError("XLS-R packet or batching changed")


def _layout(lengths):
    n = int(lengths.max())
    valid = np.arange(n)[None, :] < lengths[:, None]
    keep = np.arange(n)[None, :] < prefix(lengths)[:, None]
    ticks = np.tri(n // 4, dtype=bool).repeat(4, axis=0).repeat(4, axis=1)
    return valid, keep, ticks & valid[:, None, None, :]


@dataclass
class _Batch:
    indices: list[int]
    spans: list[slice]
    lengths: np.ndarray
    valid: np.ndarray
    keep: np.ndarray
    padded: Tensor
    counts: Tensor
    changed: Tensor
    allowed: Tensor

    @classmethod
    def build(cls, frames, lengths, offsets, indices, device):
        import torch

        group = lengths[indices]
        valid, keep, allowed = _layout(group)
        spans = [slice(offsets[i], offsets[i + 1]) for i in indices]
        padded = np.zeros((*valid.shape, frames.shape[1]), np.float32)
        for dest, span, n in zip(padded, spans, group, strict=True):
            dest[:n] = frames[span]
        changed = padded.copy()
        scale = np.linspace(1, 2, frames.shape[1], dtype=np.float32)
        changed[~keep] = np.where(padded[~keep] >= 0, -scale, scale)
        tensors = (torch.from_numpy(a).to(device) for a in (padded, group, changed, allowed))
        return cls(indices, spans, group, valid, keep, *tensors)


def _run(model, frames, counts, expected):
    import torch

    seen = []

    def capture(layer, args):
        if len(args) != 3 or args[2] is not None:
            raise ValueError("Unexpected past state during XLS-R export")
        seen.append(args[1])

    with ExitStack() as stack:
        for block in model.blocks:
            stack.enter_context(block.register_forward_pre_hook(capture))
        hidden = model(frames, counts)
    if (
        len(seen) != model.shape.depth
        or not isinstance(seen[0], torch.Tensor)
        or seen[0].dtype != torch.bool
        or any(mask is not seen[0] for mask in seen)
        or not torch.equal(seen[0], expected)
    ):
        raise ValueError("XLS-R attention does not match the independent tick and padding mask")
    shape = (*frames.shape[:2], model.shape.width)
    if len(hidden) != len(TAPS) or any(
        x.dtype != torch.float32 or x.shape != shape or x.device != frames.device for x in hidden
    ):
        raise ValueError("Unexpected XLS-R state precision or shape")
    return torch.stack(hidden).cpu().numpy()


def _equal(a, b):
    return np.array_equal(a.view(np.uint32), b.view(np.uint32))


def _checked(model, batch):
    original = _run(model, batch.padded, batch.counts, batch.allowed)
    repeated = _run(model, batch.padded, batch.counts, batch.allowed)
    if not _equal(original, repeated):
        raise ValueError("XLS-R hidden-state replay changed")
    perturbed = _run(model, batch.changed, batch.counts, batch.allowed)
    if any(not np.isfinite(x).all() or x[:, ~batch.valid].any() for x in (original, perturbed)):
        raise ValueError("Nonfinite or nonzero padded XLS-R states")
    if not _equal(original[:, batch.keep], perturbed[:, batch.keep]):
        raise ValueError("A future tick or padding changed a valid XLS-R prefix")
    return original, repeated


class Engine:
    def __init__(self, models, guard=None):
        _structure(models, ("xr", "x"))
        self.models = dict(models)
        self.guard = guard
        self.shape = models["x"].shape
        self.device = models["x"].project.weight.device
        self._check()

    def _check(self):
        import torch

        if self.guard is not None:
            self.guard()
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            raise ValueError("Autocast is forbidden during XLS-R export")
        if self.shape.taps != TAPS or any(
            model.shape != self.shape
            or not model.causal
            or any(m.training for m in model.modules())
            or any(
                p.requires_grad or p.dtype != torch.float32 or p.device != self.device
                for p in model.parameters()
            )
            for model in self.models.values()
        ):
            raise ValueError("Expected matching frozen causal FP32 XLS-R encoders")

    def encode(self, packet):
        values, evidence, _ = self._export(packet, False)
        return values, evidence

    def probe(self, packet):
        return self._export(packet, True)

    def _export(self, packet, retain):
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        self._check()
        _structure(packet, ("frames", "lengths"))
        packet = dict(packet)
        lengths = check_packet(packet, self.shape.stem)
        width = self.shape.width
        offsets = np.concatenate(([0], lengths.cumsum()))
        rows = len(lengths)
        result = {k: np.empty((rows, 2 * width), np.float32) for k in KEYS}
        states = {}
        if retain:
            states = {k: np.empty((int(offsets[-1]), width), np.float32) for k in KEYS}
        digest = hashlib.sha256()
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            for indices in batches(lengths):
                batch = _Batch.build(packet["frames"], lengths, offsets, indices, self.device)
                for name in ("xr", "x"):
                    self._branch(name, batch, result, states, digest)
        _validate(result, rows, width)
        evidence = {
            **_counts(lengths),
            **dict.fromkeys(CHECKS, True),
            "input_sha": fingerprint(packet),
            "output_sha": fingerprint(result),
            "states_sha": digest.hexdigest(),
        }
        verify(evidence, rows, int(offsets[-1]))
        return result, evidence, states

    def _branch(self, name, batch, result, states, digest):
        from adaptive_s2s.listener_reference import pool

        original, repeated = _checked(self.models[name], batch)
        for layer, hidden, replay in zip(TAPS, original, repeated, strict=True):
            key = f"{name}{layer}"
            if key not in result:
                continue
            flat = np.ascontiguousarray(hidden[batch.valid])
            pooled = pool(flat, batch.lengths)
            if not _equal(pooled, pool(np.ascontiguousarray(replay[batch.valid]), batch.lengths)):
                raise ValueError("XLS-R FP32 pooled replay changed")
            result[key][batch.indices] = pooled
            _update(digest, key, flat)
            if states:
                for span, row, n in zip(batch.spans, hidden, batch.lengths, strict=True):
                    states[key][span] = row[:n]
