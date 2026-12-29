from __future__ import annotations

from dataclasses import replace
from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .qwen_audio_bridge import inject_soft_audio_embeddings
from .timed_bridge import TimedBridge, validate_mask

LABELS = ("neutral", "happy", "sad", "angry", "fearful")
CHOICE = ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "calm", "surprised")
MASS = (0.5, 0.125, 0.125, 0.125, 0.125)
COLUMNS = tuple(CHOICE.index(k) for k in LABELS)
WIDTH = len(LABELS)


def posterior(logits: Tensor, hard=False):
    if (
        logits.ndim != 3
        or logits.shape[0] != 3
        or not logits.shape[1]
        or logits.shape[-1] != len(CHOICE)
        or logits.dtype != torch.float32
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Require three finite calibrated eight-class scores per turn")
    avg = logits.double().mean(0)
    probs = F.one_hot(avg.argmax(-1), len(CHOICE)).double() if hard else avg.softmax(-1)
    retained = probs[:, COLUMNS]
    remainder = (1 - retained.sum(1, keepdim=True)).clamp_min(0)
    return (retained + remainder * retained.new_tensor(MASS)).float()


def require_posterior(weights: Tensor, rows: int):
    if (
        weights.shape != (rows, WIDTH)
        or weights.dtype != torch.float32
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or (weights > 1).any()
        or not torch.allclose(weights.sum(1), weights.new_ones(rows), atol=2e-6, rtol=0)
    ):
        raise ValueError("Expected one normalized class distribution per turn")


def condition(slots: Tensor, weights: Tensor):
    mask = validate_mask(slots)
    require_posterior(weights, len(slots))
    expanded = weights[:, None, :] * mask.unsqueeze(-1)
    return torch.cat((slots[..., :-4], expanded, slots[..., -4:]), dim=-1)


def contrasts(vectors: Tensor, pairs: Tensor, labels: Tensor):
    if (
        vectors.ndim != 2
        or not vectors.numel()
        or vectors.dtype != torch.float32
        or not torch.isfinite(vectors).all()
    ):
        raise ValueError("Expected finite training embeddings")
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not pairs.numel()
        or pairs.dtype != torch.long
        or labels.shape != (len(vectors),)
        or labels.dtype != torch.long
        or (labels < 0).any()
        or (labels >= WIDTH).any()
        or pairs.min() < 0
        or pairs.max() >= len(vectors)
        or pairs.unique().numel() != len(vectors)
    ):
        raise ValueError("Invalid response training partition")
    neutral, expressive = pairs.unbind(1)
    which = labels[expressive]
    if (
        labels[neutral].count_nonzero()
        or which.min() == 0
        or which.unique().numel() != WIDTH - 1
        or expressive.unique().numel() != len(expressive)
    ):
        raise ValueError(
            "Require a unique expressive recording against a neutral recording for every pair"
        )
    work = vectors.double()
    delta = work[expressive] - work[neutral]
    axes = torch.stack([delta[which == code].mean(0) for code in range(1, WIDTH)])
    center = work[neutral.unique()].mean(0)
    return center.float(), axes.float()


@torch.inference_mode()
def fit(anchor: TimedBridge, slots: Tensor, pairs: Tensor, labels: Tensor):
    if (
        anchor.training
        or slots.ndim != 3
        or slots.shape[-1] != anchor.cfg.width
        or slots.device.type != "cpu"
    ):
        raise ValueError("Use the original CPU evaluation checkpoint")
    valid = validate_mask(slots)
    projected = anchor(slots)
    values = projected.double().sum(1) / valid.sum(1, keepdim=True)
    return contrasts(values.float(), pairs, labels)


class SpeechDirection(nn.Module):
    def __init__(
        self, anchor: TimedBridge, center: Tensor, axes: Tensor, gain=1.0, overwrite=False
    ):
        super().__init__()
        dim = anchor.cfg.embedding
        if (
            anchor.training
            or not isfinite(gain)
            or gain not in (-1, 0, 1, 2)
            or (overwrite and gain != 1)
            or center.shape != (dim,)
            or axes.shape != (WIDTH - 1, dim)
            or any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in (center, axes))
            or torch.linalg.matrix_rank(axes.cpu()) != WIDTH - 1
        ):
            raise ValueError("Invalid frozen contrast directions")
        self.cfg = replace(anchor.cfg, width=anchor.cfg.width + WIDTH)
        self.anchor = anchor
        self.overwrite = overwrite
        self.gain = float(gain)
        dev = anchor.center.device
        self.register_buffer("center", center.detach().to(dev).clone())
        self.register_buffer("axes", axes.detach().to(dev).clone())
        self.register_buffer(
            "inverse", torch.linalg.pinv(axes.detach().cpu().double()).float().to(dev)
        )
        self.register_buffer("prior", self.axes.new_tensor(MASS[1:]))
        self.requires_grad_(False).eval()

    def forward(self, slots: Tensor, zero=False):
        if slots.ndim != 3 or slots.shape[-1] != self.cfg.width or slots.dtype != torch.float32:
            raise ValueError("Unexpected speech feature width")
        valid = validate_mask(slots)
        cues = slots[..., -4 - WIDTH : -4]
        weights = cues[:, 0]
        require_posterior(weights, len(slots))
        if not torch.allclose(cues, weights[:, None, :] * valid.unsqueeze(-1), atol=2e-6, rtol=0):
            raise ValueError("Expected a single turn-final posterior")
        base = torch.cat((slots[..., : -4 - WIDTH], slots[..., -4:]), dim=-1)
        result = self.anchor(base)
        if zero or not self.gain:
            return result
        original = self.prior
        if self.overwrite:
            mean = result.sum(1) / valid.sum(1, keepdim=True)
            original = (mean - self.center) @ self.inverse
        shift = (weights[:, 1:] - original) @ self.axes
        return result + self.gain * shift[:, None, :] * valid.unsqueeze(-1)

    def inject(self, ids: Tensor, embeddings: Tensor, slots: Tensor, zero=False):
        soft = self(slots, zero=zero)
        return inject_soft_audio_embeddings(
            ids, embeddings, soft, slots[..., -3] > 0, audio_pad_id=self.cfg.pad
        )
