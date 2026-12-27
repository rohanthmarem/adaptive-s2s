from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from reasoning_floor_model import cross_entropy, normalize_logits

from .reasoning_floor_time_data import BINS
from .reasoning_floor_time_evidence import DT, standard
from .reasoning_floor_time_policy import SCHEDULE, Tree

RIDGE = 0.005
STEPS = 56
COUNT = len(SCHEDULE)
TASKS = {"role": 4, "continuation": 2}
HEADS = COUNT + 1
SIZE = COUNT + HEADS * sum(TASKS.values())
FORECAST = np.dtype(
    [
        ("onset", "<f4", (COUNT,)),
        *((task, "<f4", (COUNT, k)) for task, k in TASKS.items()),
        *((task + "_bit", "<f4", (COUNT, 2, k)) for task, k in TASKS.items()),
    ]
)


def sections():
    start = COUNT
    for task, k in TASKS.items():
        yield task, slice(start, start + HEADS * k), k
        start += HEADS * k


def masks():
    visible = np.zeros((BINS, SIZE), bool)
    for _, block, k in sections():
        part = visible[:, block].reshape(BINS, HEADS, k)
        part[np.arange(BINS), np.arange(1, COUNT)] = True
        part[:, -1] = True
    return visible


def outcomes(meta, y):
    yield "onset", slice(0, COUNT), meta["onset"]
    for name, region, k in sections():
        for j in range(HEADS):
            offset = region.start + j * k
            yield name + "_" + str(j), slice(offset, offset + k), y[name]


def flags(meta):
    grid = (np.arange(COUNT)[:, None] < np.arange(1, COUNT)).astype(DT)
    actual = grid[meta["onset"]]
    return (grid - actual.mean(0)) / np.maximum(actual.std(0), 0.25)


def precondition(x, visible):
    width = x.shape[1] - BINS
    curvature = np.zeros((x.shape[1], x.shape[1]), np.float64)
    for start in range(0, len(x), 512):
        block = x[start : start + 512]
        curvature += block.T @ block
    curvature *= 0.5 / len(x)
    curvature.flat[:: len(curvature) + 1] += RIDGE
    curvature[0, 0] -= RIDGE
    base_inv = np.linalg.inv(curvature[:width, :width])
    coupled = curvature[:width, width:]
    projection = base_inv @ coupled
    schur = curvature[width:, width:] - coupled.T @ projection
    base_inv = base_inv.astype(DT)
    coupled = coupled.astype(DT)
    projection = projection.astype(DT)
    inverse = np.linalg.inv(schur).astype(DT)
    diagonal = 1 / np.diag(schur).astype(DT)
    all_bins = visible.all(0)
    if np.any(visible[:, ~all_bins].sum(0) > 1):
        raise ValueError("Invalid stopping-time feature mask")

    def direction(gradient):
        result = np.empty_like(gradient)
        a, b = result[:width], result[width:]
        a[:] = base_inv @ gradient[:width]
        partial = gradient[width:] - coupled.T @ a
        b[:] = visible * partial * diagonal[:, None]
        b[:, all_bins] = inverse @ partial[:, all_bins]
        a -= projection @ b
        return result

    return direction


@dataclass(slots=True)
class Heads:
    mean: np.ndarray
    scale: np.ndarray
    grid: np.ndarray
    weight: np.ndarray
    temp: np.ndarray

    def base(self, x):
        return (
            standard(x[:, : len(self.mean)], self.mean, self.scale)
            @ self.weight[:-BINS]
        )

    def calibrate(self, x, meta, y):
        logits = self.base(x) + self.grid[meta["onset"]] @ self.weight[-BINS:]
        report = {}
        for name, cols, truth in outcomes(meta, y):
            raw = logits[:, cols]
            loss, temperature = min(
                (float(cross_entropy(normalize_logits(raw / (i / 20)), truth)), i / 20)
                for i in range(12, 37)
            )
            self.temp[cols] = temperature
            report[name] = [temperature, round(loss, 6)]
        return report

    def predict_prefix(self, x):
        if not np.isfinite(x).all():
            raise ValueError("Incomplete prefix")
        out = np.empty(len(x), FORECAST)
        base = self.base(x)
        variants = self.grid @ self.weight[-BINS:]
        out["onset"] = normalize_logits(base[:, :COUNT] / self.temp[:COUNT])
        for task, region, k in sections():
            current = base[:, region].reshape(len(x), HEADS, k)
            branches = variants[:, region].reshape(COUNT, HEADS, k)
            t = self.temp[region].reshape(HEADS, k)
            out[task] = normalize_logits(
                (current[:, None, -1] + branches[None, :, -1]) / t[-1]
            )
            for bit, i in enumerate((BINS, 0)):
                out[task + "_bit"][:, :, bit] = normalize_logits(
                    (current[:, :COUNT] + branches[i, :COUNT]) / t[:COUNT]
                )
        return out

    def plan(self, prefix, task, strategy="exact"):
        if prefix.ndim != 1:
            raise ValueError("Expected a single observation")
        scores = self.predict_prefix(prefix[None])
        return Tree(scores["onset"], scores[task], task).compile(strategy)[0]


def fit(x, y, meta, mean, scale, width):
    visible = masks()
    grid = flags(meta)
    data = x[:, : width + BINS]
    data[:, width:] = grid[meta["onset"]]
    direction = precondition(data, visible)
    w = np.zeros((len(data.T), SIZE), DT)
    for _, cols, truth in outcomes(meta, y):
        prior = np.log(np.bincount(truth, minlength=cols.stop - cols.start) + 0.5)
        w[0, cols] = prior - prior.mean()
    accelerated = w.copy()
    rows = np.arange(len(x))
    active_heads = np.arange(HEADS)
    trace = []
    for i in range(STEPS):
        error = data @ accelerated
        normalize_logits(error[:, :COUNT])
        error[rows, meta["onset"]] -= 1
        for task, cols, k in sections():
            view = error[:, cols].reshape(len(x), HEADS, k)
            normalize_logits(view)
            view[rows[:, None], active_heads, y[task][:, None]] -= 1
        gradient = np.zeros_like(w)
        for start in range(0, len(x), 1024):
            gradient += data[start : start + 1024].T @ error[start : start + 1024]
        gradient /= len(x)
        gradient[1:] += RIDGE * accelerated[1:]
        updated = accelerated - direction(gradient)
        if i in (0, STEPS // 2 - 1, STEPS - 1):
            gradient[width:] *= visible
            trace.append(float(np.max(np.abs(gradient))))
        accelerated = updated + i / (i + 3) * (updated - w)
        w = updated
    if np.any(w[width:][~visible]) or not np.isfinite(w).all():
        raise ValueError("Illegal future evidence or unstable solver")
    return Heads(mean[:width], scale[:width], grid, w, np.ones(SIZE, DT)), trace
