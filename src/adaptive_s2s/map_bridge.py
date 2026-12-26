from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .audio_hnet import UniformTickChunker


def contour(x):
    if x.shape[-1] != 42:
        raise ValueError("Expected the 20 ms acoustic channels")
    value = x[..., 32:].clone()
    value[..., 1:4] = value[..., 1:4].masked_fill(value[..., 4:5] <= 0, 0)
    return value


def exchange(rows, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["text"], row["role"]].append(i)
    indices = np.arange(len(rows))
    for group in groups.values():
        order = rng.permutation(group)
        indices[order] = np.roll(order, 1)
    return indices


def prepare(raw, hidden, arm, stride=4):
    lengths = torch.as_tensor(raw["length"], dtype=torch.long)
    if not len(lengths) or lengths.min() < 1:
        raise ValueError("A complete tick is required for every move")
    ticks = int(lengths.sum())
    valid = torch.arange(lengths.max()) < lengths[:, None]

    def pad(x):
        if len(x) != ticks:
            raise ValueError("Input tick count mismatch")
        batch = x.new_zeros((*valid.shape, *x.shape[1:]))
        batch[valid] = x
        return batch

    levels = pad(torch.as_tensor(raw["energy"]))
    quality = pad(torch.as_tensor(raw["quality"]))
    if arm in ("frames", "prosody20", "joint20"):
        frames = torch.as_tensor(raw["frames"]).reshape(ticks, 4, 42)
    if arm == "frames":
        states = pad(frames.mean(1))
    elif arm in ("timing", "prosody20"):
        states = levels[..., None]
    else:
        states = pad(torch.as_tensor(hidden))
    if arm == "alpha157_reversed":
        for row, count in enumerate(lengths.tolist()):
            for x in (states, levels, quality):
                x[row, :count] = x[row, :count].flip(0)
    chunks, mask = UniformTickChunker(states.shape[-1], stride).pack(
        states, valid, levels, quality
    )
    if arm in ("timing", "prosody20"):
        chunks = chunks[..., -4:]
    if arm in ("prosody20", "joint20"):
        trajectory = pad(contour(frames).flatten(1))
        padded = F.pad(trajectory, (0, 0, 0, -valid.size(1) % stride))
        chunks = torch.cat([padded.reshape(*mask.shape, -1), chunks], dim=-1)
    return chunks, mask


class ChunkDecision(nn.Module):
    def __init__(self, width, dim=64, dropout=0.2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.project = nn.Sequential(
            nn.Linear(width, dim), nn.GELU(), nn.LayerNorm(dim), nn.Dropout(dropout)
        )
        self.attention = nn.Linear(dim, 1)
        self.decision = nn.Sequential(
            nn.Linear(dim * 4, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1)
        )

    @torch.no_grad()
    def calibrate(self, values, valid):
        x = values[valid]
        if not x.numel() or not x.isfinite().all():
            raise ValueError("Missing or nonfinite training chunks")
        self.mean.copy_(x.mean(0))
        self.scale.copy_(x.std(0, unbiased=False).clamp_min(0.0001))

    def forward(self, values, valid):
        count = valid.sum(1)
        if (count == 0).any() or (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError("Expected one nonempty chunk prefix per move")
        x = (values.masked_fill(~valid[..., None], 0) - self.mean) / self.scale
        x = self.project(x.clamp(-6, 6)).masked_fill(~valid[..., None], 0)
        scores = self.attention(x).squeeze(-1).masked_fill(~valid, -torch.inf)
        pooled = torch.bmm(scores.softmax(1)[:, None, :], x).squeeze(1)
        last = x[torch.arange(len(x), device=x.device), count - 1]
        feature = torch.cat((x.sum(1) / count[:, None], last, pooled, x[:, 0]), dim=1)
        return self.decision(feature).squeeze(1)
