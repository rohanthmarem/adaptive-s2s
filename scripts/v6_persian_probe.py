from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from scripts.v6_persian_teacher import CFG


def folds(rows, mode):
    if mode not in CFG["protocols"] or not rows or len({r.id for r in rows}) != len(rows):
        raise ValueError("Unknown protocol, empty cohort or duplicate speech")
    config = CFG["protocols"][mode]
    groups = np.array([r.speaker for r in rows])
    speakers = np.unique(groups)
    if mode == "provided":
        assignment = np.array([r.split for r in rows])
        split = tuple(
            np.flatnonzero(assignment == name) for name in ("train", "validation", "test")
        )
        if (
            sum(map(len, split)) != len(rows)
            or [len(np.unique(groups[idx])) for idx in split] != config["groups"]
            or len(speakers) != sum(config["groups"])
        ):
            raise ValueError("Changed official speaker split")
        return [split]
    n = config["n"]
    count = len(speakers) if mode == "speaker" else len(rows)
    if count < n:
        raise ValueError("Insufficient distinct evaluation units")
    rng = np.random.default_rng(CFG["folds"]["seed"])
    units = rng.permutation(speakers if mode == "speaker" else len(rows))
    ids = groups if mode == "speaker" else np.arange(len(rows))
    chunks = [np.isin(ids, k) for k in np.array_split(units, n)]
    splits = []
    for i, test in enumerate(chunks):
        valid = chunks[(i + 1) % n]
        splits.append(
            (np.flatnonzero(~(test | valid)), np.flatnonzero(valid), np.flatnonzero(test))
        )
    return splits


def normalized(x, train, cfg):
    x = x.astype(np.float64)
    reference = x[train]
    x -= reference.mean(0)
    x /= np.maximum(reference.std(0), cfg["epsilon"])
    np.clip(x, -cfg["clip"], cfg["clip"], out=x)
    x -= x[train].mean(0)
    return x


def project(sources, names, train, rank=CFG["preprocess"]["rank"]):
    if not names or len(set(names)) != len(names) or not set(names) <= sources.keys():
        raise ValueError("Repeated or missing training view")
    n = len(sources[names[0]])
    if (
        train.ndim != 1
        or train.dtype.kind not in "iu"
        or not 0 < rank < len(train)
        or np.unique(train).size != len(train)
        or train.min() < 0
        or train.max() >= n
    ):
        raise ValueError("Invalid training projection rows")
    kg = np.zeros((n, len(train)), np.float64)
    for name in names:
        value = sources[name]
        if (
            value.ndim != 2
            or not value.shape[1]
            or len(value) != n
            or value.dtype.kind != "f"
            or not np.isfinite(value).all()
        ):
            raise ValueError("Invalid utterance moments")
        x = normalized(value, train, CFG["preprocess"])
        kg += (x @ x[train].T) / (len(names) * x.shape[1])
    start = len(train) - rank
    values, vectors = eigh(kg[train], subset_by_index=(start, len(train) - 1))
    if not np.isfinite(values).all() or values[0] <= max(values[-1], 1.0) * 1e-12:
        raise ValueError("Rank deficient training geometry")
    signs = np.sign(vectors[np.abs(vectors).argmax(0), np.arange(rank)])
    scores = kg @ (vectors * (signs / np.sqrt(values)))
    scores /= np.sqrt(np.mean(np.square(scores[train])))
    output = np.ascontiguousarray(scores[:, ::-1], dtype=np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite principal scores")
    return output
