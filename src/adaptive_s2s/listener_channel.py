from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from adaptive_s2s.speaker_views import SpeakerViews


def marginal(intent, evidence, channel):
    rows = (intent, evidence, channel)
    if (
        intent.ndim != 2
        or not len(intent)
        or intent.shape[1] != 8
        or intent.shape != evidence.shape
        or channel.shape != (8, 8)
        or any(
            not t.is_floating_point()
            or t.device != intent.device
            or t.dtype != intent.dtype
            or not torch.isfinite(t).all()
            for t in rows
        )
    ):
        raise ValueError("Expected aligned eight-way scores and a finite transition table")
    log_prior = intent.log_softmax(-1)
    conditional = (evidence[:, None, :] + channel).log_softmax(-1)
    return torch.logsumexp(log_prior[:, :, None] + conditional, dim=1)


def check_intent(labels, domains, actors):
    if (
        labels.ndim != 1
        or not len(labels)
        or any(
            np.asarray(v).dtype.kind not in "iu" or v.shape != labels.shape
            for v in (labels, domains, actors)
        )
        or np.any((domains < 6) | (domains > 8))
        or np.any((labels < 0) | (labels >= 8))
        or np.any((domains == 6) & (labels >= 6))
        or np.any((domains == 7) & (labels == 6))
        or np.any(actors < 0)
    ):
        raise ValueError("Invalid training speaker, domain or expressed label")


def permute(labels, domains, actors, seed):
    check_intent(labels, domains, actors)
    rng = np.random.default_rng(seed)
    result = labels.copy()
    for domain, actor in np.unique(np.stack([domains, actors], 1), axis=0):
        idx = (domains == domain) & (actors == actor)
        result[idx] = rng.permutation(labels[idx])
    return result


class ListenerChannel(SpeakerViews):
    def __init__(self, rank, hidden, fusion, dropout, view_dropout, kind, diagonal):
        super().__init__(rank, hidden, fusion, dropout, view_dropout)
        if kind not in ("channel", "direct") or not math.isfinite(diagonal) or diagonal <= 0:
            raise ValueError("Unknown observation model")
        self.intended = nn.Linear(self.count * 8, 8)
        nn.init.zeros_(self.intended.weight)
        nn.init.zeros_(self.intended.bias)
        self.channel = nn.Parameter(diagonal * torch.eye(8)) if kind == "channel" else None

    def components(self, current, reference):
        evidence, views = super().forward(current, reference)
        intent = evidence + self.intended(views.flatten(1))
        votes = evidence if self.channel is None else marginal(intent, evidence, self.channel)
        return votes, views, intent

    def forward(self, current, reference):
        votes, views, _ = self.components(current, reference)
        return votes, views
