from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from adaptive_s2s.deep_consensus import SevenViews
from adaptive_s2s.listener_reference import visible


class Branches(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor
    mix: torch.Tensor
    individual: torch.Tensor

    def predictions(self):
        return combine(self.first, self.second, self.mix), self.individual


def decompose(target, split):
    if (
        target.ndim != 2
        or target.shape[1] != 8
        or not len(target)
        or not target.is_floating_point()
        or not torch.isfinite(target).all()
        or (target < 0).any()
        or not torch.allclose(target.sum(-1), torch.ones_like(target[:, 0]))
    ):
        raise ValueError("Expected normalized listener votes")
    mass = target.amax(dim=1, keepdim=True)
    if split:
        winners = target == mass
        first = winners * (mass / winners.sum(dim=1, keepdim=True))
    else:
        first = mass * target
    return first, target - first, mass[:, 0]


def combine(first, second, mix):
    if (
        first.ndim != 2
        or first.shape[1] != 8
        or first.shape != second.shape
        or mix.shape != (len(first),)
    ):
        raise ValueError("Expected one mixture weight per pair of voice predictions")
    return torch.logaddexp(
        F.log_softmax(first, dim=1) + F.logsigmoid(mix)[:, None],
        F.log_softmax(second, dim=1) + F.logsigmoid(-mix)[:, None],
    )


def auxiliary(branches, target, codes, split):
    first, second, mass = decompose(target, split)
    loss = F.binary_cross_entropy_with_logits(branches.mix, mass, reduction="none")
    for logits, votes in ((branches.first, first), (branches.second, second)):
        logp = visible(logits, codes)
        if logp.shape != votes.shape or ((votes != 0) & ~logp.isfinite()).any():
            raise ValueError("A listener voted outside the visible vocabulary")
        loss = loss - (votes * logp.masked_fill(~logp.isfinite(), 0)).sum(1)
    return loss


class VoteMixture(nn.Module):
    def __init__(self, rank, hidden, fusion, dropout, view_dropout):
        super().__init__()
        self.base = SevenViews(rank, hidden, fusion, dropout, view_dropout)
        self.alternative = nn.Linear(fusion, 9)

    def branches(self, current, history):
        first, individual, latent = self.base.training_output(current, history)
        extra = self.alternative(latent)
        return Branches(first, extra[:, :8], extra[:, 8], individual)

    def forward(self, current, history):
        return self.branches(current, history).predictions()
