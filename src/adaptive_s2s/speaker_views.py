from typing import NamedTuple

import numpy as np
import torch
from torch import nn


class Projection(NamedTuple):
    mean: np.ndarray
    std: np.ndarray
    center: np.ndarray
    axes: np.ndarray
    variance: np.ndarray


def standardized(rows, mean, std):
    return np.clip((rows - mean) / std, -6, 6)


def fit_projection(rows, train, rank):
    if (
        rows.ndim != 2
        or rows.dtype != np.float32
        or not np.isfinite(rows).all()
        or train.dtype.kind != "b"
        or train.shape != (len(rows),)
        or not 0 < rank <= min(train.sum() - 1, rows.shape[1])
    ):
        raise ValueError("Invalid training features or projection rank")
    sample = rows[train].astype(np.float64)
    mean = sample.mean(0)
    std = np.maximum(sample.std(0), 1e-5)
    x = standardized(sample, mean, std)
    center = x.mean(0)
    x -= center
    values, axes = np.linalg.eigh(x.T @ x / len(x))
    variance = values[::-1][:rank].copy()
    if not np.isfinite(variance).all() or variance[-1] <= 1e-10:
        raise ValueError("Insufficient projection support")
    axes = axes[:, ::-1][:, :rank].copy()
    pivots = np.abs(axes).argmax(0)
    axes *= np.sign(axes[pivots, np.arange(rank)])
    return Projection(mean, std, center, axes, variance)


def project(basis, rows, power):
    if (
        rows.ndim != 2
        or rows.dtype != np.float32
        or not np.isfinite(rows).all()
        or power not in (0.0, 0.25)
        or any(a.shape != (rows.shape[1],) for a in basis[:3])
        or basis.variance.ndim != 1
        or not basis.variance.size
        or basis.axes.shape != (rows.shape[1], basis.variance.size)
        or not all(a.dtype == np.float64 and np.isfinite(a).all() for a in basis)
        or (basis.variance <= 1e-10).any()
        or (basis.std < 1e-5).any()
    ):
        raise ValueError("Incompatible projection")
    x = standardized(rows, basis.mean, basis.std) - basis.center
    raw = (x @ basis.axes) / basis.variance**power
    rms = np.sqrt(np.mean(basis.variance ** (1 - 2 * power)))
    result = (raw / rms).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite projected turn")
    return result


def block(width, hidden, dropout):
    return nn.Sequential(
        nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)
    )


class SpeakerViews(nn.Module):
    count = 5

    def __init__(self, rank, hidden, fusion, dropout, view_dropout):
        super().__init__()
        if not 0 <= view_dropout <= 1 or min(rank, hidden, fusion) < 1:
            raise ValueError("Invalid view geometry or dropout")
        self.rank = rank
        self.view_dropout = view_dropout
        self.paths = nn.ModuleList(block(rank * 2, hidden, dropout) for _ in range(self.count))
        self.heads = nn.ModuleList(nn.Linear(hidden, 8) for _ in range(self.count))
        self.fusion = nn.Sequential(
            block(hidden * self.count, fusion, dropout), nn.Linear(fusion, 8)
        )

    def forward(self, current, reference):
        if (
            current.ndim != 2
            or current.shape[1] != self.rank * self.count
            or reference.shape != current.shape
        ):
            raise ValueError("Expected five aligned current and earlier turn summaries")
        pieces = current.split(self.rank, dim=1)
        delta = (current - reference).split(self.rank, dim=1)
        active = torch.ones(
            (len(current), self.count, 1), device=current.device, dtype=current.dtype
        )
        if self.training and self.view_dropout:
            active[:, 1:].bernoulli_(1 - self.view_dropout)
        hidden = []
        logits = []
        for net, head, x, change in zip(self.paths, self.heads, pieces, delta, strict=True):
            h = net(torch.cat((x, change), dim=1))
            hidden.append(h)
            logits.append(head(h))
        single = torch.stack(logits, dim=1)
        residual = (single * active).sum(dim=1) / active.sum(dim=1)
        combined = (torch.stack(hidden, dim=1) * active).flatten(1)
        return self.fusion(combined) + residual, single
