from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import gated_wave as wave


def extend(teacher: wave.GatedContext, prefix_weights: dict[str, Tensor], cut: int):
    if cut not in teacher.shape.taps[:-1] or teacher.training:
        raise ValueError("Require a frozen checkpoint with an interior tap")
    model = wave.convert(teacher)
    high = []
    for name, p in model.named_parameters():
        if p.requires_grad and name.startswith("blocks.") and int(name.split(".")[1]) >= cut:
            high.append(p)
            p.requires_grad_(False)
    wave.load_adaptation(model, prefix_weights)
    model.requires_grad_(False)
    for p in high:
        p.requires_grad_(True)
    return model


def require(ok: Tensor, message: str):
    if ok.is_cuda:
        torch._assert_async(ok, message)
    elif not ok:
        raise ValueError(message)


def mask(x: Tensor, n: Tensor):
    if (
        x.ndim != 3
        or not x.numel()
        or x.shape[1] % 4
        or not x.is_floating_point()
        or n.device != x.device
        or n.shape != (x.shape[0],)
        or n.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Require padded speech sequences and one frame count per clip")
    require(((n > 0) & (n <= x.shape[1]) & (n % 4 == 0)).all(), "Invalid frame counts")
    return torch.arange(x.shape[1], device=x.device)[None, :] < n[:, None]


@dataclass(frozen=True)
class Attention:
    relative: Tensor
    blocked: Tensor
    padding: Tensor


def attention(prefix: wave.GatedContext, hidden: Tensor, lengths: Tensor):
    if not prefix.causal or hidden.ndim != 3 or hidden.shape[-1] != prefix.shape.width:
        raise ValueError("Incompatible causal prefix")
    valid = mask(hidden, lengths)
    keys = torch.arange(hidden.shape[1], device=hidden.device)
    ids = wave.buckets(keys[None] - keys[:, None], prefix.shape)
    rel = prefix.bias(ids).permute(2, 0, 1)
    future = keys[None] // 4 > keys[:, None] // 4
    return Attention(rel, ~valid[:, None, None, :] | future, ~valid[:, :, None])


class Suffix(nn.Module):
    def __init__(self, model, cut):
        super().__init__()
        self.blocks = model.blocks[cut:]
        self.taps = tuple(i - cut for i in model.shape.taps if i > cut)

    def forward(self, x: Tensor, layout: Attention):
        values = []
        for i, block in enumerate(self.blocks, 1):
            x, _ = block(x, layout.relative, layout.blocked, None)
            if i in self.taps:
                values.append(x.masked_fill(layout.padding, 0))
        return tuple(values)


def split(model: wave.GatedContext, cut: int):
    if not model.causal or cut not in model.shape.taps[:-1]:
        raise ValueError("Missing causal boundary")
    dims = replace(model.shape, taps=tuple(i for i in model.shape.taps if i <= cut))
    with torch.device("meta"):
        low = wave.GatedContext(dims, causal=True)
    low.blocks = model.blocks[:cut]
    for name in ("norm", "project", "position", "bias"):
        setattr(low, name, getattr(model, name))
    if any(p.requires_grad for p in low.parameters()):
        raise ValueError("Prefix is still trainable")
    return low.eval(), Suffix(model, cut)


def average(x: Tensor, valid: Tensor, n: Tensor):
    return x.float().masked_fill(~valid[:, :, None], 0).sum(1) / n[:, None]


class Head(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.readout = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 8))

    def forward(self, x: Tensor, n: Tensor):
        valid = mask(x, n)
        m = average(x, valid, n)
        centered = x.float() - m[:, None, :]
        sd = average(centered.square(), valid, n).clamp_min(1e-10).sqrt()
        return self.readout(torch.cat([m, sd], dim=1)).float()


def match(pred, teacher, n: Tensor):
    if (
        len(pred) != 2
        or len(teacher) != 2
        or any(t.shape != pred[0].shape for t in (*teacher, *pred))
    ):
        raise ValueError("Expected two equally shaped hidden sequences per model")
    valid = mask(pred[0], n)
    loss = 0
    for a, b in zip(pred, teacher, strict=True):
        sim = F.cosine_similarity(a.float(), b.float(), dim=-1)
        frame = (sim.masked_fill(~valid, 0).sum(1) / n).mean()
        clip = F.cosine_similarity(average(a, valid, n), average(b, valid, n), dim=-1).mean()
        loss = loss + 0.35 * (1 - frame) + 0.15 * (1 - clip)
    return loss


def classify(logits: Tensor, labels: Tensor, widths: Tensor, paired: bool):
    if (
        logits.ndim != 2
        or logits.shape[1] != 8
        or not logits.numel()
        or not logits.is_floating_point()
        or any(
            t.shape != (len(logits),) or t.device != logits.device or t.dtype != torch.long
            for t in (labels, widths)
        )
    ):
        raise ValueError("Require one eight-way prediction and class space per item")
    require(
        (((widths == 6) | (widths == 8)) & (labels >= 0) & (labels < widths)).all(),
        "Invalid acted speech class",
    )
    excluded = torch.arange(8, device=logits.device)[None, :] >= widths[:, None]
    scores = logits.float().masked_fill(excluded, -torch.inf)
    ce = F.cross_entropy(scores, labels)
    if not paired:
        return ce
    if len(labels) % 2:
        raise ValueError("Incomplete pairs")
    y = labels.reshape(-1, 2)
    require(((widths[::2] == widths[1::2]) & (y[:, 0] != y[:, 1])).all(), "Incompatible pair")
    margin = scores[::2].gather(1, y) - scores[1::2].gather(1, y)
    rank = F.softplus((margin[:, 1] - margin[:, 0]) * 0.5).mean()
    return (ce + rank) * 0.5
