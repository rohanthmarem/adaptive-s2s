from typing import NamedTuple

import numpy as np


class Pools(NamedTuple):
    mixed: np.ndarray
    single: np.ndarray
    foreign: np.ndarray


def groups(speakers):
    x = np.asarray(speakers)
    if x.ndim != 1 or x.dtype.kind not in "iu" or x.size == 0:
        raise ValueError("Expected a vector of integer speaker indices")
    ids, counts = np.unique(x, return_counts=True)
    if len(ids) < 2 or not np.array_equal(ids, np.arange(len(ids))) or min(counts) < 64:
        raise ValueError("Need consecutive speakers and at least 64 items each")
    return ids


def calibration_rows(speakers, other_n, draws, seed):
    speakers = np.asarray(speakers)
    ids = groups(speakers)
    if not isinstance(other_n, int) or other_n < 64 or not isinstance(draws, int) or draws <= 0:
        raise ValueError("Invalid size for unlabelled pools")
    rng = np.random.default_rng(seed)
    rows = Pools(*(np.empty((len(ids), draws, 64), dtype=np.int64) for _ in range(3)))
    same = [np.flatnonzero(speakers == k) for k in ids]
    for k in ids:
        candidates = np.flatnonzero(speakers != k)
        available = ids[ids != k]
        for j in range(draws):
            rows.mixed[k, j] = rng.choice(candidates, 64, replace=False)
            who = int(rng.choice(available))
            rows.single[k, j] = rng.choice(same[who], 64, replace=False)
            rows.foreign[k, j] = rng.choice(other_n, 64, replace=False)
    return rows


def check_logits(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 7 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite seven-class scores")
    return x


def domain_anchor(domains):
    if not domains:
        raise ValueError("Missing development anchors")
    return np.mean([check_logits(x).mean(axis=0) for x in domains], axis=0)


def corrections(logits, other, anchor, rows, speakers):
    x = check_logits(logits)
    other = check_logits(other)
    center = np.asarray(anchor, dtype=np.float64)
    labels = np.asarray(speakers)
    ids = groups(labels)
    if center.shape != (7,) or not np.isfinite(center).all() or len(labels) != len(x):
        raise ValueError("Expected one domain anchor and aligned speaker partitions")
    for pool, n in zip(rows, (len(x), len(x), len(other)), strict=True):
        if (
            pool.ndim != 3
            or pool.shape != rows.mixed.shape
            or pool.dtype.kind not in "iu"
            or pool.shape[0] != len(ids)
            or pool.shape[-1] != 64
            or not pool.shape[1]
            or pool.min() < 0
            or pool.max() >= n
            or (np.diff(np.sort(pool, axis=-1), axis=-1) == 0).any()
        ):
            raise ValueError("Malformed calibration inventory")
    if (
        any((labels[p] == ids[:, None, None]).any() for p in [rows.mixed, rows.single])
        or (np.ptp(labels[rows.single], axis=2) != 0).any()
    ):
        raise ValueError("Invalid calibration speakers")
    target = x[rows.mixed]
    means = {k: target[:, :, :k].mean(axis=2) for k in (4, 16, 64)}
    return {
        "none": np.zeros_like(means[64]),
        **{f"n{k}": center - v for k, v in means.items()},
        "n64_single": center - x[rows.single].mean(2),
        "foreign": center - other[rows.foreign].mean(2),
        "n64_zero": -means[64],
    }
