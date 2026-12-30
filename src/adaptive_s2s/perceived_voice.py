from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import deep_voice as deep


class Readout(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.heads = nn.ModuleList(deep.Head(width) for _ in range(2))

    def forward(self, states: tuple[Tensor, ...], n: Tensor) -> Tensor:
        if len(states) != len(self.heads) or states[0].shape != states[1].shape:
            raise ValueError("Expected two aligned upper layers")
        return torch.stack(
            [
                head(F.normalize(x.float(), dim=-1, eps=1e-12), n)
                for head, x in zip(self.heads, states, strict=True)
            ]
        )


def losses(
    scores: Tensor, votes: Tensor, widths: Tensor, paired: bool
) -> tuple[Tensor, Tensor]:
    if (
        scores.ndim != 2
        or not scores.numel()
        or scores.shape[1] != 8
        or votes.shape != scores.shape
        or widths.shape != (len(scores),)
        or not scores.is_floating_point()
        or not votes.is_floating_point()
        or widths.dtype != torch.long
        or votes.device != scores.device
        or widths.device != scores.device
        or (paired and len(scores) % 2)
    ):
        raise ValueError("Expected one eight-way histogram and corpus width per clip")
    visible = torch.arange(8, device=scores.device)[None] < widths[:, None]
    deep.require(((widths == 6) | (widths == 8)).all(), "Unknown voting inventory")
    deep.require(torch.isfinite(scores).all(), "Nonfinite vote scores")
    deep.require(
        (votes >= 0).all()
        & ((votes.sum(-1) - 1).abs() < 1e-5).all()
        & (visible | (votes == 0)).all(),
        "Invalid or invisible votes",
    )
    logs = (
        scores.masked_fill(~visible, -torch.inf)
        .log_softmax(-1)
        .masked_fill(~visible, 0)
    )
    ce = -(votes * logs).sum(-1).mean()
    if not paired:
        return ce, ce
    deep.require(
        (widths[::2] == widths[1::2]).all(), "Contrasts must share a voting inventory"
    )
    conditional = logs.reshape(-1, 2, 8).log_softmax(1).reshape_as(logs)
    return ce, -(votes * conditional).sum(-1).mean()


def objective(
    scores: Tensor, votes: Tensor, widths: Tensor, paired: bool, mix: float
) -> Tensor:
    if scores.ndim != 3 or len(scores) != 2 or not 0 <= mix <= 1:
        raise ValueError("Expected two classifier outputs and a convex loss weight")
    values = []
    for prediction in scores.unbind():
        ce, conditional = losses(prediction, votes, widths, paired)
        values.append((1 - mix) * ce + mix * conditional if paired and mix else ce)
    return torch.stack(values).mean()
