from typing import NamedTuple

import numpy as np
import torch
from torch import nn


class Projection:
    def __init__(self, width, seed):
        if width <= 0:
            raise ValueError("Invalid projection width")
        self.width = width
        self.seed = seed
        self.weights = {}

    def matrix(self, d):
        if d not in self.weights:
            rng = np.random.default_rng(self.seed)
            self.weights[d] = rng.standard_normal((d, self.width), dtype=np.float32) / np.float32(
                np.sqrt(d)
            )
        return self.weights[d]

    def transform(self, arm, clock, signal, taps):
        n = len(clock)
        if (
            clock.shape != (n, 4)
            or signal.shape != (n, 210)
            or not np.isfinite(clock).all()
            or not np.isfinite(signal).all()
            or np.any(clock[:, 0] <= 0)
            or np.any(clock[:, 1:] < 0)
            or np.any(clock[:, 2:] > 1)
        ):
            raise ValueError("Invalid word measurements")
        x = np.zeros((n, 214 + 6 * self.width), np.float32)
        x[:, 0] = np.log(clock[:, 0])
        x[:, 1] = np.log1p(clock[:, 1] / 0.02)
        x[:, 2:4] = clock[:, 2:4]
        if arm != "clock":
            x[:, 4:214] = signal
        if arm in ("clock", "raw"):
            if taps is not None:
                raise ValueError("Unexpected encoder information in baseline")
            return x
        if (
            arm
            not in (
                "wide_final",
                "wide_now",
                "wide_fused",
                "joint_fused",
                "continued_fused",
                "guided_medium232_fused",
            )
            or taps is None
            or taps.ndim != 4
            or taps.shape[:3] != (n, 2, 3)
            or not taps.shape[-1]
            or not np.isfinite(taps).all()
        ):
            raise ValueError("Invalid tapped features")
        if arm == "wide_now":
            x[:, 3] = 0.0
        weights = self.matrix(taps.shape[-1])
        dest = x[:, 214:].reshape(n, 2, 3, self.width)
        for lag in range(1 if arm == "wide_now" else 2):
            for tap in (2,) if arm == "wide_final" else range(3):
                dest[:, lag, tap] = taps[:, lag, tap].astype(np.float32) @ weights
        return x


def moments(x, train):
    if x.ndim != 2 or train.dtype.kind != "b" or train.shape != (len(x),) or not train.any():
        raise ValueError("Expected a nonempty training mask")
    part = x[train]
    if not np.isfinite(part).all():
        raise ValueError("Non-finite training features")
    center = part.mean(0, dtype=np.float64)
    square = np.zeros_like(center)
    for left in range(0, len(part), 1024):
        delta = part[left : left + 1024] - center
        square += np.einsum("ij,ij->j", delta, delta)
    return center.astype(np.float32), np.sqrt(square / len(part)).clip(1e-4).astype(np.float32)


def normalize(x, center, scale):
    if (
        x.ndim != 2
        or center.shape != x.shape[1:]
        or scale.shape != center.shape
        or (scale <= 0).any()
        or not np.isfinite(center + scale).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Incomplete normalization")
    z = x.astype(np.float32, copy=True)
    z -= center
    z /= scale
    return np.clip(z, -5, 5, out=z)


def offsets(lengths):
    n = np.asarray(lengths)
    if n.ndim != 1 or not n.size or n.dtype.kind not in "iu" or (n < 1).any():
        raise ValueError("Expected positive words per utterance")
    return np.r_[0, n.astype(np.int64).cumsum()]


def rotate_acoustics(x, lengths):
    boundaries = offsets(lengths)
    if x.ndim != 2 or x.shape[1] < 5 or boundaries[-1] != len(x):
        raise ValueError("Inconsistent word offsets")
    order = np.arange(len(x)) - 1
    order[boundaries[:-1]] = boundaries[1:] - 1
    rotated = x[order]
    rotated[:, :4] = x[:, :4]
    return rotated


class WordLayout(NamedTuple):
    lengths: torch.Tensor
    group: torch.Tensor
    neighbors: torch.Tensor


def layout(lengths, radius):
    boundaries = offsets(lengths)
    counts = np.diff(boundaries)
    group = np.repeat(np.arange(len(counts)), counts)
    windows = np.arange(len(group))[:, None] + np.arange(-radius, radius + 1)
    valid = (windows >= boundaries[group, None]) & (windows < boundaries[group + 1, None])
    windows[~valid] = len(group)
    return WordLayout(torch.from_numpy(counts), torch.from_numpy(group), torch.from_numpy(windows))


class WordHead(nn.Module):
    def __init__(self, features, hidden, radius, dropout):
        super().__init__()
        self.radius = radius
        self.project = nn.Sequential(nn.Linear(features, hidden), nn.GELU())
        self.read = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear((2 * radius + 2) * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, words, batch):
        counts, group, window = batch
        if (
            words.ndim != 2
            or len(group) != len(words)
            or window.shape != (len(words), 2 * self.radius + 1)
        ):
            raise ValueError("Mismatched word context")
        h = self.project(words)
        total = h.new_zeros((len(counts), h.size(1))).index_add_(0, group, h)
        relative = h - (total / counts[:, None]).index_select(0, group)
        padded = torch.cat((relative, h.new_zeros(1, h.size(1))))
        neighborhood = padded.index_select(0, window.flatten()).view(len(words), -1)
        return self.read(torch.cat((h, neighborhood), 1)).squeeze(-1)
