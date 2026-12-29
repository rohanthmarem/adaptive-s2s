from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .listener_reference import pool


def validate_bank(values, widths, rows):
    if (
        not widths
        or values.keys() != widths.keys()
        or rows < 1
        or any(
            width < 1
            or values[k].shape != (rows, width)
            or values[k].dtype != np.float32
            or not np.isfinite(values[k]).all()
            for k, width in widths.items()
        )
    ):
        raise ValueError("Missing or invalid acoustic moments")


def pooled_taps(states, lengths, directional=False):
    if (
        states.ndim != 3
        or states.dtype != torch.float32
        or lengths.shape != (len(states),)
        or lengths.dtype.kind not in "iu"
        or not len(states)
        or not 0 < lengths.min() <= lengths.max() == states.size(1)
    ):
        raise ValueError("Invalid tap lengths or precision")
    mask = (
        torch.arange(states.size(1))[None]
        < torch.from_numpy(lengths.astype(np.int64, copy=False))[:, None]
    )
    valid = states[mask]
    if directional:
        valid = F.normalize(valid, p=2.0, dim=-1, eps=1e-12)
    return pool(valid.numpy(), lengths)


@torch.inference_mode()
def acoustic_moments(context, sequences, batches, names, directional=()):
    groups = [list(ids) for ids in batches]
    rows = len(sequences)
    shape = context.shape
    if (
        not rows
        or not context.causal
        or context.training
        or any(p.requires_grad for p in context.parameters())
        or len(names) != len(shape.taps)
        or len(set(names)) != len(names)
        or len(set(directional)) != len(directional)
        or not set(directional) <= set(names)
    ):
        raise ValueError("Expected frozen causal encoder with one name per layer")
    indices = [i for ids in groups for i in ids]
    if (
        not all(groups)
        or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in indices)
        or sorted(indices) != list(range(rows))
    ):
        raise ValueError("Each turn must be present exactly once")
    if any(
        x.ndim != 2
        or x.shape[1] != shape.stem
        or not len(x)
        or len(x) % 4
        or x.dtype != np.float16
        or not np.isfinite(x).all()
        for x in sequences
    ):
        raise ValueError("Required one complete set of stem frames per turn")
    widths = dict.fromkeys(names, 2 * shape.width)
    result = {k: np.empty((rows, w), np.float32) for k, w in widths.items()}
    for ids in groups:
        x = pad_sequence([torch.from_numpy(sequences[i]).float() for i in ids], batch_first=True)
        n = np.asarray([len(sequences[i]) for i in ids], np.int64)
        layers = context(x, torch.from_numpy(n))
        for k, hidden in zip(names, layers, strict=True):
            if hidden.shape != (*x.shape[:2], shape.width):
                raise ValueError("Layer and input shapes do not agree")
            result[k][ids] = pooled_taps(hidden, n, k in directional)
        del layers, hidden
    validate_bank(result, widths, rows)
    return result
