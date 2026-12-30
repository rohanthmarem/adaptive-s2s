from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from adaptive_s2s.speaker_views import Projection, standardized


def subspace(values: np.ndarray, axes: np.ndarray, kind: str) -> np.ndarray:
    if kind == "full":
        return values
    if kind not in ("retained", "discarded"):
        raise ValueError("Unknown acoustic subspace")
    retained = (values @ axes) @ axes.T
    return retained if kind == "retained" else values - retained


def components(basis: Projection, rows: np.ndarray, kind: str) -> np.ndarray:
    if (
        rows.ndim != 2
        or not len(rows)
        or rows.shape[1:] != basis.mean.shape
        or rows.dtype != np.float32
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Invalid uncompressed speech features")
    x = standardized(rows, basis.mean, basis.std) - basis.center
    return subspace(x, basis.axes, kind)


def train_scale(
    basis: Projection, rows: np.ndarray, train: np.ndarray, kind: str, floor: float
) -> float:
    if (
        train.shape != (len(rows),)
        or train.dtype != np.bool_
        or not train.any()
        or not math.isfinite(floor)
        or floor <= 0
    ):
        raise ValueError("Invalid training support or normalization floor")
    indices = np.flatnonzero(train)
    squares = 0.0
    for start in range(0, len(indices), 512):
        values = components(basis, rows[indices[start : start + 512]], kind)
        squares += float(np.sum(values**2))
    scale = math.sqrt(squares / (len(indices) * rows.shape[1]))
    if not math.isfinite(scale):
        raise ValueError("Invalid subspace energy")
    return max(floor, scale)


def features(
    basis: Projection, rows: np.ndarray, kind: str, scale: float
) -> np.ndarray:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid acoustic normalization")
    result = (components(basis, rows, kind) / scale).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite acoustic projection input")
    return result


class Update(nn.Module):
    def __init__(
        self, taps: int, width: int, outputs: int, rank: int, gain: float, seed: int
    ):
        super().__init__()
        if not (taps > 0 and 0 < rank <= min(width, outputs) and 0 < gain < math.inf):
            raise ValueError("Invalid low-rank update")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        raw = torch.randn(taps, width, rank, generator=generator, dtype=torch.float32)
        self.left = nn.Parameter(raw / math.sqrt(width))
        self.right = nn.Parameter(torch.zeros(taps, rank, outputs, dtype=torch.float32))
        self.gain = gain

    def forward(self, projected: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        taps, width, _ = self.left.shape
        outputs = taps * self.right.shape[-1]
        if (
            projected.ndim != 2
            or projected.shape[1] < outputs
            or inputs.shape != (len(projected), taps, width)
        ):
            raise ValueError("Mismatched speech taps or rows")
        delta = inputs.transpose(0, 1).bmm(self.left).bmm(self.right)
        corrected = projected[:, -outputs:] + self.gain * delta.transpose(0, 1).flatten(
            1
        )
        return torch.cat((projected[:, :-outputs], corrected), dim=1)

    @torch.no_grad()
    def merge(
        self, index: int, basis: Projection, kind: str, power: float, scale: float
    ) -> Projection:
        if (
            not 0 <= index < len(self.left)
            or basis.axes.shape != (self.left.shape[1], self.right.shape[2])
            or power not in (0.0, 0.25)
            or not 0 < scale < math.inf
        ):
            raise ValueError("Mismatched projection and correction")
        left = subspace(self.left[index].double().numpy().T, basis.axes, kind).T
        delta = left @ self.right[index].double().numpy()
        rms = np.sqrt(np.mean(basis.variance ** (1 - 2 * power)))
        axes = basis.axes + delta * (self.gain * rms / scale * basis.variance**power)
        if not np.isfinite(axes).all():
            raise ValueError("Nonfinite merged projection")
        return basis._replace(axes=axes)
