import numpy as np
import torch
from torch.nn import functional as F


def _intervals(times, size, step):
    spans = np.asarray(times, dtype=np.float64)
    if (
        spans.ndim != 2
        or spans.shape[1] != 2
        or not len(spans)
        or not np.isfinite(spans).all()
        or np.any(spans[:, 0] < 0)
        or np.any(spans[:, 1] <= spans[:, 0])
        or not np.isfinite(step)
        or step <= 0
        or np.any(spans[1:, 0] < spans[:-1, 1] - 1e-6)
    ):
        raise ValueError("Invalid or overlapping word intervals")
    a, b = spans.T
    edge = np.arange(size + 1, dtype=np.float64) * step
    overlap = np.maximum(0.0, np.minimum(edge[1:], b[:, None]) - np.maximum(edge[:-1], a[:, None]))
    overlap[overlap < 1e-12] = 0.0
    mass = overlap.sum(1)
    weights = overlap / np.where(mass > 0, mass, 1.0)[:, None]
    return weights.astype(np.float32), (mass / (b - a)).clip(0, 1).astype(np.float32)


def reduce_intervals(times, values, step):
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Require a finite frame by channel matrix")
    weights, coverage = _intervals(times, len(x), step)
    return weights @ x, coverage


def measure_words(times, frames):
    x = np.asarray(frames, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 42 or not len(x) or len(x) % 4 or not np.isfinite(x).all():
        raise ValueError("Expected complete groups of four causal frames")
    weights, coverage = _intervals(times, len(x), 0.02)
    _, delayed = _intervals(times, max(0, len(x) // 4 - 2), 0.08)
    a, b = np.asarray(times, dtype=np.float64).T
    clock = np.column_stack((b - a, np.maximum(0, a - np.r_[0, b[:-1]]), coverage, delayed))
    mean = weights @ x
    sd = np.sqrt(np.maximum(weights @ (x * x) - mean * mean, 0.0))
    maximum = np.zeros_like(mean)
    minimum = np.zeros_like(mean)
    edge = np.zeros_like(mean)
    for i, w in enumerate(weights):
        word = x[w > 0]
        if len(word):
            maximum[i] = word.max(0)
            minimum[i] = word.min(0)
            edge[i] = word[-1] - word[0]
    return clock.astype(np.float32), np.column_stack((mean, sd, maximum, minimum, edge))


def capture_layers(model, frames, taps):
    if (
        not taps
        or sorted(set(taps)) != list(taps)
        or min(taps) < 1
        or max(taps) > len(model.layers)
        or model.training
        or frames.ndim != 3
        or not frames.size(1)
        or frames.size(1) % 4
    ):
        raise ValueError("Expected distinct ascending taps, eval mode and complete ticks")
    result = []

    def observe(module, args, value):
        hidden = value[0]
        result.append(F.layer_norm(hidden, (hidden.size(-1),)))

    handles = [model.layers[t - 1].register_forward_hook(observe) for t in taps]
    try:
        model.encode(frames)
        return torch.stack(result, 2)
    finally:
        for handle in handles:
            handle.remove()


def pool_layers(times, states):
    if states.ndim != 3 or not len(states):
        raise ValueError("Expected ticks, taps, channels")
    x = states.reshape(len(states), -1)
    pooled = [reduce_intervals(times, x[lag:], 0.08)[0] for lag in (0, 2)]
    return np.stack(pooled, 1).reshape(len(times), 2, *states.shape[1:])
