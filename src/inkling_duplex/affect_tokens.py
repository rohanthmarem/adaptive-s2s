import math

import torch
from torch import nn

from .qwen_audio_bridge import (
    QWEN35_AUDIO_END_ID,
    QWEN35_AUDIO_PAD_ID,
    QWEN35_AUDIO_START_ID,
    inject_soft_audio_embeddings,
)

AFFECTS = ("neutral", "happy", "sad", "angry", "fearful")
SLOTS = 8


def native_span(ids):
    if (
        ids.ndim != 2
        or not len(ids)
        or ids.shape[1] < SLOTS + 2
        or ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected a batch of tokenized requests")
    positions = torch.arange(ids.shape[1], device=ids.device)
    starts = ids == QWEN35_AUDIO_START_ID
    offset = positions - starts.int().argmax(1, keepdim=True)
    if not (
        torch.equal(starts, offset == 0)
        and torch.equal(ids == QWEN35_AUDIO_PAD_ID, (offset > 0) & (offset <= SLOTS))
        and torch.equal(ids == QWEN35_AUDIO_END_ID, offset == SLOTS + 1)
        and (ids == QWEN35_AUDIO_END_ID).any(1).all()
    ):
        raise ValueError("Expected exactly one uninterrupted native audio span")


class AffectTokens(nn.Module):
    def __init__(self, width, rms):
        super().__init__()
        if (
            type(width) is not int
            or width < 1
            or type(rms) not in (int, float)
            or not math.isfinite(rms)
            or rms <= 0
        ):
            raise ValueError("Expected positive embedding width and scale")
        self.rms = float(rms)
        self.codes = nn.Parameter(torch.randn(len(AFFECTS), SLOTS, width, dtype=torch.float32))

    @property
    def trainable(self):
        return self.codes.numel()

    def forward(self, indices, zero=False):
        if (
            indices.ndim != 1
            or indices.dtype not in (torch.int32, torch.int64)
            or not len(indices)
            or torch.any((indices < 0) | (indices >= len(AFFECTS)))
        ):
            raise ValueError("Expected one delivery code per turn")
        values = self.codes.index_select(0, indices.to(self.codes.device))
        if zero:
            return torch.zeros_like(values)
        scale = values.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()
        return values * (self.rms * scale)

    def inject(self, ids, embeddings, slots, zero=False):
        native_span(ids)
        values = self(slots, zero)
        valid = torch.ones(values.shape[:2], device=values.device, dtype=torch.bool)
        return inject_soft_audio_embeddings(ids, embeddings, values, valid)

    def export(self):
        return {"names": AFFECTS, "codes": self.codes.detach().cpu().clone(), "rms": self.rms}

    @classmethod
    def restore(cls, record):
        if set(record) != {"names", "codes", "rms"} or record["names"] != AFFECTS:
            raise ValueError("Unknown affect table")
        weights = record["codes"]
        if (
            not isinstance(weights, torch.Tensor)
            or weights.dtype != torch.float32
            or weights.ndim != 3
            or weights.shape[:2] != (len(AFFECTS), SLOTS)
            or not torch.isfinite(weights).all()
            or torch.any(weights.square().mean(-1) < 1e-12)
        ):
            raise ValueError("Invalid or empty affect vectors")
        with torch.random.fork_rng(devices=[]):
            result = cls(weights.shape[2], record["rms"])
        result.load_state_dict({"codes": weights})
        return result.eval()
