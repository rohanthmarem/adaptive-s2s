from __future__ import annotations

import torch
from torch.nn import functional as F

from adaptive_s2s.speaker_views import SpeakerViews

MODES = ("nested", "split", "gate", "flat_merged")


def check_layout(z):
    if (
        z.ndim < 2
        or z.shape[-1] != 8
        or not z.numel()
        or not z.is_floating_point()
        or not z.isfinite().all()
    ):
        raise ValueError("Expected finite eight-channel classification scores")


def log_prob(z, mode):
    check_layout(z)
    if mode not in MODES:
        raise ValueError("Unregistered label resolution")
    if mode == "flat_merged":
        return z.log_softmax(-1)
    split = mode in ("nested", "split")
    gate = mode in ("nested", "gate")
    shared = z[..., :6] if split else z[..., :7]
    if not gate:
        shared = torch.cat((shared, z[..., 7:]), -1)
    base = shared.log_softmax(-1)
    if gate:
        surprise = F.logsigmoid(z[..., 7:])
        other = base + F.logsigmoid(-z[..., 7:])
    else:
        surprise = base[..., -1:]
        other = base[..., :-1]
    if split:
        split_score = z[..., 6:7]
        calm = other[..., 4:5] + F.logsigmoid(split_score)
        neutral = other[..., 4:5] + F.logsigmoid(-split_score)
        other = torch.cat((other[..., :4], neutral, other[..., 5:6], calm), -1)
    return torch.cat((other, surprise), -1)


def project(z, codes):
    check_layout(z)
    if (
        z.ndim != 2
        or codes.shape != (len(z),)
        or codes.dtype not in (torch.int64, torch.int32, torch.uint8)
        or torch.any((codes < 6) | (codes > 8))
    ):
        raise ValueError("Mismatched label support")
    merge = codes != 8
    neutral = torch.where(merge, torch.logaddexp(z[:, 4], z[:, 6]), z[:, 4])
    calm = z[:, 6].masked_fill(merge, -torch.inf)
    surprise = z[:, 7].masked_fill(codes == 6, -torch.inf)
    tail = torch.stack((neutral, z[:, 5], calm, surprise), -1)
    return torch.cat((z[:, :4], tail), 1).log_softmax(-1)


def loss(z, target, codes):
    ll = project(z, codes)
    if (
        target.shape != ll.shape
        or not target.is_floating_point()
        or not target.isfinite().all()
        or (target < 0).any()
        or not torch.allclose(target.sum(-1), torch.ones_like(target[:, 0]), atol=2e-6)
    ):
        raise ValueError("Invalid listener vote distribution")
    if ((target > 0) & ~ll.isfinite()).any():
        raise ValueError("Vote given to an unavailable class")
    return -(target * ll.masked_fill(~ll.isfinite(), 0)).sum(-1)


def objective(joint, views, target, codes, weight):
    n = SpeakerViews.count
    if views.shape != (len(joint), n, 8) or not 0 <= weight <= 1:
        raise ValueError("Invalid view loss specification")
    individual = loss(
        views.flatten(0, 1), target.repeat_interleave(n, 0), codes.repeat_interleave(n)
    )
    return loss(joint, target, codes) + weight * individual.view(-1, n).mean(1)


class ConditionalViews(SpeakerViews):
    def __init__(self, rank, hidden, fusion, dropout, view_dropout, *, mode):
        if mode not in MODES:
            raise ValueError("Unknown classification scheme")
        super().__init__(rank, hidden, fusion, dropout, view_dropout)
        self.mode = mode

    def forward(self, current, reference):
        joint, views = super().forward(current, reference)
        return log_prob(joint, self.mode), log_prob(views, self.mode)
