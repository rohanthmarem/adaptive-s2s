from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


EPS = 1e-8
TICK = 1280
VIEWS = ("ordered", "sorted", "shuffled", "shift")
FITS = ("ordered", "energy", "global", "sorted", "shuffled", "acted")
ARMS = FITS + ("shift", "foreign", "literal", "first", "second")
CONTROLS = ("literal", "first", "second", "energy", "global", "sorted", "shuffled", "shift", "foreign")
LEGACY = (8, 11, 12, 18, 22)
FIELDS = (
    "seconds", "voiced_fraction", "voiced_pitch_mean", "voiced_pitch_sd",
    "voiced_pitch_p10", "voiced_pitch_p90", "relative_db_mean", "relative_db_sd",
    "tilt_mean", "tilt_sd", "periodicity_mean", "periodicity_sd",
) + tuple(f"pitch_cos_{k}" for k in range(1, 9))


def complete(frames, end_sample):
    if (
        not isinstance(frames, np.ndarray) or frames.ndim != 2 or frames.shape[1] != 42
        or frames.dtype != np.dtype("<f2") or type(end_sample) is not int or end_sample < 0
    ):
        raise ValueError("Expected a 20 ms FP16 frame sequence and nonnegative sample clock")
    ticks = end_sample // TICK
    if ticks > 64 or 4 * ticks > len(frames):
        raise ValueError("Acoustic cutoff extends beyond available frames")
    active = frames[:4 * ticks]
    if not np.isfinite(active).all() or (np.abs(active) > 4).any():
        raise ValueError("Invalid causal frame")
    return active


def _pitch_order(values, variant, identifier):
    if variant == "ordered":
        return values
    if variant == "sorted":
        return np.sort(values)
    if variant == "shuffled":
        seed = int.from_bytes(identifier[:8], "big")
        return np.random.Generator(np.random.PCG64(seed)).permutation(values)
    if variant == "shift":
        return np.roll(values, len(values) // 2)
    raise ValueError("Unknown pitch transformation")


def _describe(active, identifier, variants):
    pitch = active[active[:, 36] > 0, 33].astype(np.float64)
    globals_ = np.zeros(12, dtype=np.float64)
    globals_[:2] = len(active) / 50, len(pitch) / len(active)
    if len(pitch):
        globals_[2:4] = pitch.mean(), pitch.std()
        globals_[4:6] = np.quantile(pitch, [0.1, 0.9], method="linear")
    for j, column in enumerate((32, 38, 37)):
        series = active[:, column].astype(np.float64)
        globals_[6 + 2 * j:8 + 2 * j] = series.mean(), series.std()
    rows = np.zeros((len(variants), 20), np.float64)
    rows[:, :12] = globals_
    if globals_[3] > EPS:
        n = len(pitch)
        width = min(n - 1, 8)
        indices = np.arange(n, dtype=np.float64) + 0.5
        frequencies = np.pi * np.arange(1, width + 1)[:, None]
        basis = np.cos(frequencies * indices / n) / n
        z = (pitch - globals_[2]) / globals_[3]
        for row, name in zip(rows, variants, strict=True):
            row[12:12 + width] = basis @ _pitch_order(z, name, identifier)
    return rows


def contour(frames, end_sample):
    active = complete(frames, end_sample)
    if not len(active):
        return np.zeros(20, np.float64), False
    return _describe(active, None, ("ordered",))[0], True


def features(active, identifier):
    return _describe(active, identifier, VIEWS)


@dataclass(frozen=True)
class Descriptors:
    values: np.ndarray
    fingerprints: np.ndarray

    def __getitem__(self, name):
        return self.values[:, VIEWS.index(name)]

    def summary(self):
        x = self["ordered"]
        return {
            "clips": len(x),
            "unvoiced": int(np.count_nonzero(x[:, 1] == 0)),
            "flat_voiced": int(np.count_nonzero((x[:, 1] > 0) & (x[:, 3] <= EPS))),
            "mean": x.mean(0).tolist(),
            "sd": x.std(0).tolist(),
            "min": x.min(0).tolist(),
            "max": x.max(0).tolist(),
        }

    def shift(self, training):
        x = self["ordered"]
        outside = (x < training["min"]) | (x > training["max"])
        return self.summary() | {"outside_training_range_fraction": outside.mean(0).tolist()}


def extract(rows, count, *, describe=features, exclude=()):
    table = np.empty((count, len(VIEWS), 20), np.float64)
    hashes = np.empty((count, 32), np.uint8)
    seen = {bytes(row) for row in exclude}
    size = 0
    for i, frames in enumerate(rows):
        if i >= count or not len(frames) or len(frames) % 4:
            raise ValueError("Unexpected sequence count or incomplete tick")
        active = complete(frames, TICK * (len(frames) // 4))
        identifier = hashlib.sha256(active.tobytes()).digest()
        if identifier in seen:
            raise ValueError("Repeated complete acoustic sequence")
        seen.add(identifier)
        hashes[i] = np.frombuffer(identifier, np.uint8)
        table[i] = describe(active, identifier)
        size += 1
    if not count or size != count or not np.isfinite(table).all():
        raise ValueError("Incomplete or nonfinite acoustic table")
    return Descriptors(table, hashes)


def triplets(n):
    if n <= 0 or n % 3:
        raise ValueError("Training requires complete LO, MD, HI triplets")
    return (np.arange(0, n, 3)[:, None, None] + np.array([[1, 0], [2, 0], [2, 1]])).reshape(-1, 2)


def fit_delta(x, pairs, mean_voice_intensity):
    if (
        x.ndim != 2 or x.shape[1] != 20 or x.dtype != np.float64
        or mean_voice_intensity.shape != (len(x),) or not len(pairs)
        or pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu"
        or (pairs < 0).any() or (pairs >= len(x)).any() or (pairs[:, 0] == pairs[:, 1]).any()
        or not np.isfinite(x).all() or not np.isfinite(mean_voice_intensity).all()
    ):
        raise ValueError("Invalid paired design")
    high, low = pairs.T
    delta = x[high] - x[low]
    scale = np.maximum(np.sqrt(np.square(delta).mean(axis=0)), EPS)
    z = delta / scale
    y = mean_voice_intensity[high] - mean_voice_intensity[low]
    return np.linalg.solve(z.T @ z + 10 * np.eye(20), z.T @ y) / scale


def fit(bank, target):
    rows = bank["ordered"]
    pairs = triplets(len(rows))
    coefficients = []
    for name in FITS:
        design = bank[name] if name in VIEWS else rows
        if name == "energy":
            design = rows * np.isin(np.arange(20), [0, 6, 7])
        if name == "global":
            design = rows * (np.arange(20) < 12)
        labels = np.tile([20.0, 50.0, 80.0], len(rows) // 3) if name == "acted" else target
        coefficients.append(fit_delta(design, pairs, labels))
    return np.stack(coefficients)


def predict(bank, coefficients, names):
    if (
        coefficients.shape != (len(FITS), 20) or not np.isfinite(coefficients).all()
        or len(names) != 1440 or len(bank["ordered"]) != len(names)
    ):
        raise ValueError("Invalid transfer design")
    scores = {
        name: bank[name if name in VIEWS else "ordered"] @ weights
        for name, weights in zip(FITS, coefficients, strict=True)
    }
    scores["shift"] = bank["shift"] @ coefficients[0]
    scores["foreign"] = np.roll(scores["ordered"].reshape(24, 60), -1, axis=0).ravel()
    scores["literal"] = np.array([int(name.split("-")[3]) for name in names])
    scores["first"] = np.tile([1, 0], 720)
    scores["second"] = 1 - scores["first"]
    return np.stack([scores[arm] for arm in ARMS], axis=1)
