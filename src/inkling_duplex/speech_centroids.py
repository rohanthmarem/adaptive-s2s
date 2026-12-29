from __future__ import annotations

import torch
from torch import Tensor

from .speech_direction import LABELS, require_posterior
from .timed_bridge import validate_mask

BINS = 8
SIZE = 324
SECONDS = 0.32
TONES = len(LABELS)


def durations(x: Tensor) -> Tensor:
    validate_mask(x)
    if x.size(-1) != SIZE or x.dtype != torch.float32:
        raise ValueError("Expected 320 channels with four timed fields")
    return x[:, :, -3].double()


def rebin(x: Tensor, source: Tensor, target: Tensor) -> Tensor:
    def boundaries(delta):
        total = delta.sum(1, keepdim=True)
        end = delta.cumsum(1) / total
        return (end - delta / total).unsqueeze(1), end.unsqueeze(1)

    a, b = boundaries(source)
    c, d = boundaries(target)
    overlap = (torch.minimum(b, d.mT) - torch.maximum(a, c.mT)).clamp_min(0)
    area = overlap.sum(-1, keepdim=True)
    weights = overlap / torch.where(area > 0, area, 1.0)
    return (weights @ x.double()).float()


def fixed(x: Tensor) -> Tensor:
    x[:, :, -3] = SECONDS
    x[:, :, -4] = x[:, :, -3].cumsum(1)
    return x


def normalize(x: Tensor) -> Tensor:
    source = durations(x)
    target = source.new_ones(len(x), BINS)
    return fixed(rebin(x, source, target))


def check(table: Tensor) -> None:
    ticks = durations(table)
    if table.shape != (TONES, BINS, SIZE) or not (ticks.float() == SECONDS).all():
        raise ValueError("Expected one fixed eight-slot speech trajectory per delivery")


def fit(slots: Tensor, labels: Tensor, speakers: Tensor) -> Tensor:
    normalized = normalize(slots).double()
    if (
        any(
            t.shape != (len(slots),) or t.dtype != torch.long or t.device != slots.device
            for t in (labels, speakers)
        )
        or set(labels.tolist()) != set(range(TONES))
        or (speakers < 0).any()
    ):
        raise ValueError("Expected aligned training speakers covering all deliveries")
    centroids = []
    for k in range(TONES):
        keep = labels == k
        recordings = normalized[keep]
        ids = speakers[keep]
        actors = [recordings[ids == i].mean(0) for i in ids.unique()]
        centroids.append(torch.stack(actors).mean(0))
    table = torch.stack(centroids).float()
    check(table)
    return table


def render(table: Tensor, posterior: Tensor, *, soft=False) -> Tensor:
    check(table)
    if posterior.ndim != 2 or not len(posterior) or posterior.device != table.device:
        raise ValueError("Expected one delivery distribution per utterance")
    require_posterior(posterior, len(posterior))
    if not soft:
        return table[posterior.argmax(1)]
    return fixed((posterior.double() @ table.double().flatten(1)).float().reshape(-1, BINS, SIZE))


def clocked(table: Tensor, posterior: Tensor, query: Tensor) -> Tensor:
    target = durations(query)
    if len(query) != len(posterior):
        raise ValueError("One query clock per posterior is required")
    source = render(table, posterior)
    output = rebin(source, durations(source), target)
    output[:, :, -4:] = query[:, :, -4:]
    validate_mask(output)
    return output


def ablate(table: Tensor, mode: str) -> Tensor:
    check(table)
    if mode == "energy_only":
        result = table.clone()
        result[:, :, :-4] = table[:, :, :-4].mean(0)
        return result
    if mode == "flattened":
        return fixed(table.mean(1, keepdim=True).expand_as(table).clone())
    if mode == "time_reversed":
        return fixed(table.flip(1))
    raise ValueError("Unknown centroid ablation")
