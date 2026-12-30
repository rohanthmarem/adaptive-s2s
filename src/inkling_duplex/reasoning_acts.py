from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 1024
RANK = 32
HEADS = 4
CHANNELS = 980
SLOTS = 3


def _rms(x):
    value = x.float()
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)


class ActAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, RANK, bias=False)
        self.memory = nn.Linear(CHANNELS, 2 * RANK, bias=False)
        self.positions = nn.Parameter(torch.empty(SLOTS, RANK))
        self.output = nn.Linear(RANK, WIDTH, bias=False)
        nn.init.normal_(self.positions, std=0.02)
        nn.init.zeros_(self.output.weight)

    def project(self, hidden, audio):
        if (
            hidden.dtype != torch.float16 or hidden.ndim != 2 or hidden.size(1) != WIDTH
            or audio.dtype != torch.float32 or audio.shape != (len(hidden), SLOTS, CHANNELS)
            or audio.device != hidden.device
        ):
            raise ValueError("Expected one FP16 text state and three ordered FP32 audio slots per row")
        query = self.query(_rms(hidden))
        keys, values = self.memory(audio).chunk(2, dim=-1)
        width = RANK // HEADS
        keys = (keys + self.positions).reshape(-1, SLOTS, HEADS, width)
        score = (keys * query.reshape(-1, 1, HEADS, width)).sum(-1) / math.sqrt(width)
        weights = score.softmax(dim=1).unsqueeze(-1)
        attended = (weights * values.reshape(-1, SLOTS, HEADS, width)).sum(1).reshape(-1, RANK)
        return self.output(query + (1 + query.tanh()) * attended)

    def forward(self, hidden, audio, *, enabled=True, valid=None):
        if not enabled or audio is None:
            return hidden
        if valid is not None:
            if valid.dtype != torch.bool or valid.shape != (len(hidden),) or valid.device != hidden.device:
                raise ValueError("Expected a boolean availability value per row")
            audio = torch.where(valid[:, None, None], audio, 0.0)
        residual = self.project(hidden, audio)
        result = (hidden.float() + residual).half()
        return result if valid is None else torch.where(valid[:, None], result, hidden)


class ActReadout(nn.Module):
    def __init__(self, norm, head):
        super().__init__()
        if (
            norm.shape != (WIDTH,) or head.shape != (4, WIDTH)
            or norm.dtype != torch.float16 or head.dtype != torch.float16
            or not torch.isfinite(norm).all() or not torch.isfinite(head).all()
        ):
            raise ValueError("Expected frozen native Qwen norm weights and four output rows")
        self.register_buffer("scale", 1.0 + norm.detach().float())
        self.register_buffer("head", head.detach().float())

    def forward(self, hidden):
        if hidden.dtype != torch.float16 or hidden.ndim != 2 or hidden.size(1) != WIDTH:
            raise ValueError("Expected final pre-normalization FP16 states")
        normalized = (_rms(hidden) * self.scale).half()
        return F.linear(normalized.float(), self.head)


class ActClassifier(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 3))
