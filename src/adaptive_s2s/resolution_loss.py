from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from adaptive_s2s.resolution import DetailBranch, DetailConfig, TeacherInput
from adaptive_s2s.streaming_affect import AttentivePool


class Targets(NamedTuple):
    speech: Tensor
    mid: Tensor
    final: Tensor


def channel_stats(data, indices):
    if not indices.numel():
        raise ValueError("Empty normalization set")
    stats = {}
    for name in Targets._fields:
        x = data[name][indices].float()
        std, mean = torch.std_mean(x.reshape(-1, x.shape[-1]), dim=0, correction=0)
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("Invalid teacher scale")
        stats[name] = (mean, std.clamp_min(1e-5))
    return stats


def normalize_targets(batch, indices, stats):
    return Targets(
        *(
            (batch[name][indices].float() - stats[name][0]) / stats[name][1]
            for name in Targets._fields
        )
    )


def distance(x, y):
    return 1 - F.cosine_similarity(x.float(), y.float(), dim=-1, eps=1e-6).mean()


def predictions_loss(predicted: Targets, target: Targets, spec: dict):
    lag = spec["lag"]
    if (
        predicted.speech.ndim != 3
        or lag < 0
        or lag + 1 >= predicted.speech.size(1)
        or predicted.mid.shape != predicted.speech.shape
        or predicted.final.ndim != 2
        or predicted.final.size(0) != predicted.mid.size(0)
        or any(x.shape != y.shape for x, y in zip(predicted, target, strict=True))
    ):
        raise ValueError("Invalid teacher alignment")
    length = predicted.speech.size(1) - lag
    speech = predicted.speech[:, lag:].float()
    mid = predicted.mid[:, lag:].float()
    speech_target = target.speech[:, :length]
    mid_target = target.mid[:, :length]
    change = (
        distance(speech.diff(dim=1), speech_target.diff(dim=1))
        + distance(mid.diff(dim=1), mid_target.diff(dim=1))
    ) * 0.5
    values = torch.stack(
        (
            distance(speech, speech_target),
            distance(mid, mid_target),
            distance(predicted.final, target.final),
            change,
        )
    )
    weights = values.new_tensor([spec[key] for key in (*Targets._fields, "change")])
    return (values * weights).sum(), values.detach()


class ResolutionStudent(nn.Module):
    def __init__(self, cfg: DetailConfig):
        super().__init__()
        self.branch = DetailBranch(cfg)
        self.speech = nn.Linear(cfg.hidden, 96)
        self.mid = nn.Linear(cfg.hidden, 96)
        self.pool = AttentivePool(cfg.hidden)
        self.final = nn.Linear(cfg.hidden * 2, 768)

    def forward(self, inputs: TeacherInput, condition: str, generator=None) -> Targets:
        h, _ = self.branch(inputs, condition, generator=generator)
        valid = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        pooled = self.pool(h, valid)
        return Targets(self.speech(h), self.mid(h), self.final(pooled))
