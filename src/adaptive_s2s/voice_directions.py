from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .gated_stream import SelectedContext

FLOOR = 1e-12
TAPS = (8, 16, 20, 24)


def direction(x: Tensor) -> Tensor:
    if x.ndim != 3 or not x.numel() or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected nonempty floating point speech frames")
    return F.normalize(x, p=2.0, dim=-1, eps=FLOOR)


class Selection(SelectedContext):
    def __init__(self, trunk):
        if trunk.shape.taps != TAPS:
            raise ValueError("Expected the complete upper-layer context")
        super().__init__(trunk, (8, 16, 24))

    def select(self, states):
        first, second, last = super().select(states)
        return first, second, direction(last)
