from dataclasses import dataclass

import numpy as np


def _groups(lengths, n):
    a = np.asarray(lengths)
    if a.ndim != 1 or a.dtype.kind not in "iu" or not len(a) or min(a) < 1 or sum(map(int, a)) != n:
        raise ValueError("Need positive word counts for every utterance")
    return a.astype(np.int64)


def _binary(y, n):
    if y.shape != (n,) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Need a binary training target containing both outcomes")
    return y.astype(np.int64)


def _center(x, lengths):
    sums = np.add.reduceat(x, np.r_[0, np.cumsum(lengths[:-1])], axis=0)
    means = sums / lengths.reshape(-1, *([1] * (x.ndim - 1)))
    return x - np.repeat(means, lengths, axis=0)


def relatives(x, lengths):
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Expected finite word measurements by channel")
    counts = _groups(lengths, len(values))
    return np.column_stack((values, _center(values, counts)))


@dataclass(frozen=True)
class WordHead:
    mean: np.ndarray
    sd: np.ndarray
    beta: np.ndarray
    bias: float

    def raw(self, x, lengths):
        inputs = relatives(x, lengths)
        if inputs.shape[1:] != self.mean.shape:
            raise ValueError("Acoustic channels changed")
        return np.clip((inputs - self.mean) / self.sd, -5, 5) @ self.beta + self.bias

    def __call__(self, x, lengths):
        return _center(self.raw(x, lengths), np.asarray(lengths, dtype=np.int64))

    def cues(self, x, lengths, temperature):
        if not 0 <= temperature <= 20:
            raise ValueError("Unregistered inverse temperature")
        return (self(x, lengths) * temperature).clip(-6, 6)


def fit(x, lengths, y):
    values = relatives(x, lengths)
    rows, width = values.shape
    target = _binary(np.asarray(y), rows)
    mean = values.mean(0)
    sd = values.std(0).clip(1e-5)
    z = ((values - mean) / sd).clip(-5, 5)
    weights = rows / (2 * np.bincount(target)[target])
    offset = np.average(z, axis=0, weights=weights)
    a = (z - offset) * np.sqrt(weights[:, None])
    b = (target - 0.5) * np.sqrt(weights)
    gram = a @ a.T if width > rows else a.T @ a
    gram.flat[:: len(gram) + 1] += 0.15 * width
    beta = a.T @ np.linalg.solve(gram, b) if width > rows else np.linalg.solve(gram, a.T @ b)
    if not np.isfinite(beta).all():
        raise ValueError("Invalid word model")
    return WordHead(mean, sd, beta, float(0.5 - offset @ beta))


@dataclass(frozen=True)
class Reliability:
    temperature: float
    count: int
    nll: float
    top: float
    ece: float
    gap: float


def calibration(scores, lengths, y):
    score = np.asarray(scores, dtype=np.float64)
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("Expected a finite score for each word")
    n = _groups(lengths, len(score))
    target = _binary(np.asarray(y), len(score))
    grid = np.arange(401) / 20
    losses, confidence, correct, gap = [], [], [], []
    start = 0
    for size in n:
        end = start + size
        part = target[start:end]
        vals = score[start:end]
        start = end
        if size < 2 or part.sum() != 1:
            continue
        logits = (vals - vals.max())[:, None] * grid[None, :]
        normalizer = np.log(np.exp(logits).sum(0))
        losses.append(normalizer - logits[part.argmax()])
        confidence.append(np.exp(-normalizer))
        correct.append(int(vals.argmax() == part.argmax()))
        gap.append(vals[part.argmax()] - vals[part == 0].mean())
    if not losses:
        raise ValueError("No single-emphasis calibration examples")
    risk = np.mean(losses, axis=0)
    idx = int(risk.argmin())
    p = np.asarray(confidence)[:, idx]
    bins = np.minimum(9, (p * 10).astype(np.int64))
    ece = np.abs(np.bincount(bins, weights=p - np.array(correct))).sum() / len(correct)
    return Reliability(
        float(grid[idx]),
        len(correct),
        float(risk[idx]),
        float(np.mean(correct)),
        float(ece),
        float(np.mean(gap)),
    )
