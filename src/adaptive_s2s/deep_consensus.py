from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s.speaker_views import SpeakerViews


class SevenViews(SpeakerViews):
    count = 7

    def training_output(self, current, history):
        hidden = []
        with self.fusion[0][2].register_forward_hook(
            lambda module, inputs, output: hidden.append(output)
        ):
            scores, individual = self(current, history)
        (state,) = hidden
        return scores, individual, state


def groups(codes, speakers):
    if (
        codes.ndim != 1
        or codes.shape != speakers.shape
        or not codes.size
        or codes.dtype.kind not in "iu"
        or not np.isin(codes, [6, 7, 8]).all()
    ):
        raise ValueError("Invalid speaker partition")
    keys = list(zip(codes.tolist(), speakers.tolist(), strict=True))
    ids = {key: i for i, key in enumerate(sorted(set(keys)))}
    return np.array([ids[key] for key in keys], dtype=np.int64)


def permutation(ids, rng):
    if (
        ids.ndim != 1
        or not ids.size
        or ids.dtype.kind not in "iu"
        or ids.max() >= len(ids)
        or not np.array_equal(np.unique(ids), np.arange(ids.max() + 1))
    ):
        raise ValueError("Invalid speaker groups")
    result = np.empty(ids.size, np.int64)
    for i in range(int(ids.max()) + 1):
        rows = np.flatnonzero(ids == i)
        result[rows] = rng.permutation(rows)
    return result


def agreement(embedding, votes, codes, speakers, temperature):
    n = len(embedding)
    if (
        embedding.ndim != 2
        or not n
        or not embedding.shape[1]
        or not embedding.is_floating_point()
        or not math.isfinite(temperature)
        or temperature <= 0
        or codes.shape != (n,)
        or speakers.shape != (n,)
        or codes.dtype != torch.long
        or speakers.dtype != torch.long
        or votes.shape != (n, 8)
        or not votes.is_floating_point()
        or not torch.isfinite(embedding).all()
        or not torch.isfinite(votes).all()
        or (votes < 0).any()
        or (votes.sum(1) - 1).abs().max() > 1e-5
        or (codes < 6).any()
        or (codes > 8).any()
    ):
        raise ValueError("Invalid listener comparison")
    eligible = (codes[:, None] == codes) & (speakers[:, None] != speakers)
    weight = (votes @ votes.T).masked_fill(~eligible, 0)
    mass = weight.sum(1, keepdim=True)
    target = weight / mass.masked_fill(mass == 0, 1)
    unit = F.normalize(embedding, dim=1)
    score = unit @ unit.T / temperature
    scores = score.masked_fill(~eligible, torch.finfo(score.dtype).min)
    return -(target * F.log_softmax(scores, dim=1)).sum(1)
