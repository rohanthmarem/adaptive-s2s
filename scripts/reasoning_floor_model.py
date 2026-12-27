from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from reasoning_floor_context import HASH_WIDTH, NATIVE, POOL, SLICES, STATE, WIDTH

ARMS = (
    "word",
    "duration",
    "context",
    "raw",
    "guided",
    "fused",
    "context160",
    "fused160",
)
ARMS_INDEX = {name: i for i, name in enumerate(ARMS)}
GROUPS = (
    ("constant", "word"),
    ("constant", "word", "duration"),
    ("constant", "word", "duration", "context"),
)
COMBINATIONS = (
    *GROUPS,
    (*GROUPS[-1], "raw"),
    (*GROUPS[-1], "guided"),
    (*GROUPS[-1], "raw", "guided"),
    (*GROUPS[-1], "lag"),
    (*GROUPS[-1], "raw", "guided", "lag"),
)
K = 4
DT = np.float32
LAMBDA = 0.005
ITERATIONS = 56
GUIDED = SLICES["guided"]
RAW = SLICES["raw"]


def project(source, count):
    total = np.zeros(STATE, np.float64)
    cross = np.zeros((STATE, STATE), np.float64)
    for start in range(0, count, 512):
        n = min(512, count - start)
        block = (
            np.fromfile(source, dtype="<f2", count=n * STATE)
            .reshape(n, STATE)
            .astype(DT)
        )
        total += block.sum(0, dtype=np.float64)
        cross += block.T @ block
    center = total / count
    cov = cross / count - np.outer(center, center)
    values, vecs = np.linalg.eigh(cov)
    basis = vecs[:, ::-1][:, :NATIVE].copy()
    peak = np.argmax(np.abs(basis), axis=0)
    basis *= np.sign(basis[peak, np.arange(NATIVE)])
    if not np.isfinite(basis).all() or values[-NATIVE] <= 0:
        raise ValueError("Unusable acoustic projection")
    return (
        center.astype(DT),
        basis.astype(DT),
        float(values[-NATIVE:].sum() / values.sum()),
    )


@cache
def contrasts(n):
    if n < 1:
        raise ValueError("Empty acoustic window")
    x = np.arange(n, dtype=DT) - (n - 1) / 2
    x2 = x * x
    x2 -= x2.mean()
    values = np.stack([x, x2])
    denom = np.sqrt((values * values).sum(1) * n)
    return values / np.where(denom > 0, denom, 1)[:, None]


def summarize(raw, target):
    n, d = raw.shape
    if n < 1 or d != NATIVE or len(target) != POOL:
        raise ValueError("Unexpected acoustic width or duration")
    summary = target.reshape(4, d)
    summary[0] = raw.mean(axis=0)
    centered = raw - summary[0]
    summary[1] = np.sqrt(np.einsum("ij,ij->j", centered, centered) / n)
    summary[2:] = contrasts(n) @ raw


def acoustic(row, frames, guided, center, basis):
    if len(frames) != len(guided) * 4 or guided.shape[1] != STATE:
        raise ValueError("Misaligned raw or hidden tick lengths")
    summarize(frames, row[RAW])
    summarize((guided - center) @ basis, row[GUIDED])


def selected(groups):
    return np.concatenate(
        [np.arange(SLICES[name].start, SLICES[name].stop) for name in groups]
    )


def normalization(x):
    n = len(x)
    mean = x.mean(axis=0, dtype=np.float64)
    variance = np.einsum("ij,ij->j", x, x, dtype=np.float64) / n - mean**2
    scale = np.minimum(1 / np.sqrt(np.maximum(variance, 1e-12)), 50.0)
    mean[0] = 0
    scale[0] = 1
    scale[SLICES["word"]] = np.minimum(scale[SLICES["word"]], 6)
    scale[SLICES["duration"]] = np.minimum(scale[SLICES["duration"]], 6) * 0.6
    ctx = scale[SLICES["context"]]
    ctx[:] = np.minimum(ctx, 6) * 0.65
    ctx[-HASH_WIDTH:] *= 0.45
    scale[RAW] *= 0.32
    scale[GUIDED] *= 0.32
    return mean.astype(DT), scale.astype(DT)


def transform(x, mean, scale):
    x -= mean
    x *= scale
    np.clip(x, -5, 5, out=x)
    if not np.isfinite(x.sum(dtype=np.float64)):
        raise ValueError("Non-finite acoustic design")
    return x


def normalize_logits(z):
    z -= z.max(axis=-1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=-1, keepdims=True)
    return z


def fit(x, y):
    if x.dtype != DT or x.shape != (len(y), WIDTH) or set(y) != {0, 1, 2, 3}:
        raise ValueError("Expected all four classes with compact feature storage")
    n = len(y)
    m = len(ARMS)
    mean, scale = normalization(x)
    transform(x, mean, scale)
    bound = (x.T @ x).astype(np.float64) * (0.5 / n)
    bound.flat[:: WIDTH + 1] += LAMBDA
    bound[0, 0] -= LAMBDA
    indices = [selected(columns) for columns in COMBINATIONS]
    inverses = [np.linalg.inv(bound[np.ix_(ids, ids)]).astype(DT) for ids in indices]
    w = np.zeros((WIDTH, m * K), DT)
    start = np.log(np.bincount(y, minlength=K) / n)
    w[0] = np.tile(start - start.mean(), m)
    accel = w.copy()
    target = np.eye(K, dtype=DT)[y, None, :]
    trace = []
    for i in range(ITERATIONS):
        residual = normalize_logits((x @ accel).reshape(n, m, K))
        residual -= target
        grad = x.T @ residual.reshape(n, m * K) / n
        grad[1:] += LAMBDA * accel[1:]
        updated = accel.copy()
        for j, (keep, inv) in enumerate(zip(indices, inverses, strict=True)):
            region = slice(j * K, (j + 1) * K)
            updated[keep, region] -= inv @ grad[keep, region]
        if i in (0, ITERATIONS // 2 - 1, ITERATIONS - 1):
            trace.append(
                [
                    float(np.max(np.abs(grad[keep, j * K : (j + 1) * K])))
                    for j, keep in enumerate(indices)
                ]
            )
        accel = updated + (i / (i + 3)) * (updated - w)
        w = updated
    unsupported = [np.setdiff1d(np.arange(WIDTH), chosen) for chosen in indices]
    if not np.isfinite(w).all() or any(
        np.any(w[unused, j * K : (j + 1) * K]) for j, unused in enumerate(unsupported)
    ):
        raise ValueError("Unusable parameters or forbidden feature")
    return Model(mean, scale, w, np.ones(m, DT)), trace


def cross_entropy(p, y):
    return -np.mean(
        np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)), dtype=np.float64
    )


@dataclass(slots=True)
class Model:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    temperatures: np.ndarray

    def logits(self, x):
        return (x @ self.weights).reshape(len(x), len(ARMS), K)

    def normalize(self, x):
        return transform(x, self.mean, self.scale)

    def calibrate(self, x, y):
        z = self.logits(x)
        for i in range(len(ARMS)):

            def loss(t, i=i):
                return cross_entropy(normalize_logits(z[:, i] / t), y)

            self.temperatures[i] = min((step / 20 for step in range(12, 37)), key=loss)

    def predict(self, x):
        return normalize_logits(self.logits(x) / self.temperatures[None, :, None])

    def provisional(self, values):
        if values.shape != (WIDTH,) or not np.isfinite(values).all():
            return 3
        i = ARMS_INDEX["fused"]
        row = self.normalize(values[None].astype(DT))
        out = row @ self.weights[:, K * i : K * (i + 1)]
        scores = normalize_logits(out / self.temperatures[i])[0]
        best = int(np.argmax(scores))
        return best if scores[best] >= 0.75 else 3
