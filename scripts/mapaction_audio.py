from __future__ import annotations

from time import perf_counter

import numpy as np

from scripts.mapaction_data import (
    BATCH,
    CACHE,
    FOLDS,
    OUT,
    PIN,
    PINS,
    SOURCE,
    bytes_path,
    code,
    controls,
    divide,
    identities,
    report,
    source,
    summary,
    written,
)
from scripts.maptask_download import WORK, checksum, save
from scripts.maptask_report import encode

WIDTH = 48
STRIDE = 4
PARTS = ("train", "dev")


def sequence_features(values, lengths, *, stride=1):
    x = values.astype(np.float32, copy=False)
    if (
        x.ndim != 2
        or lengths.ndim != 1
        or len(x) != lengths.sum()
        or np.any(lengths < 1)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Mismatched or nonfinite sequence")
    end = lengths.cumsum()
    start = end - lengths
    n = np.repeat(lengths, lengths).astype(np.float32)
    relative = np.arange(len(x)) - np.repeat(start, lengths)
    if stride > 1:
        edges = np.flatnonzero(relative % stride == 0)
        pooled = np.add.reduceat(x, edges, axis=0)
        pooled /= np.diff(np.r_[edges, len(x)])[:, None]
        return sequence_features(pooled, (lengths + stride - 1) // stride)
    t = (2 * relative + 1).astype(np.float32) - n
    spread = (n * n - 1) / 3
    u = t / np.sqrt(np.where(n > 1, spread, 1))
    q = (t * t - spread) / np.sqrt(np.where(n > 2, 4 * (n * n - 1) * (n * n - 4) / 45, 1))
    q[n <= 2] = 0

    def mean(z):
        return np.add.reduceat(z, start, axis=0) / lengths.astype(np.float32)[:, None]

    center = mean(x)
    sd = np.sqrt(np.maximum(0, mean((x - np.repeat(center, lengths, axis=0)) ** 2)))
    return np.stack((center, sd, mean(x * u[:, None]), mean(x * q[:, None]), x[end - 1] - x[start]), axis=1)


def blocks(part, rows, kind, ledger):
    manifest = source(part)["manifest"]
    name = "frames" if kind == "frames" else "alpha157"
    stamp = {
        "manifest": manifest,
        "encoder": PINS["frontend" if name == "frames" else "encoder"],
        "frontend": PINS["frontend"],
        "schema": 1,
    }
    for i in range(0, len(rows), BATCH):
        ids = [r["id"] for r in rows[i : i + BATCH]]
        suffix = f"{part}/{name}/{i:05}.npz"
        path = WORK / "embeddings" / suffix
        digest = checksum(path)
        if ledger.setdefault(suffix, digest) != digest:
            raise ValueError("Input block changed")
        with np.load(path, allow_pickle=False) as f:
            if not np.array_equal(f["ids"], ids) or any(f[k].item() != v for k, v in stamp.items()):
                raise ValueError("Wrong audio cache identity")
            length = f["length"]
            frames = f["frames"].reshape(-1, 4, 42).mean(1) if name == "frames" else f["hidden"]
            if (
                frames.shape != (length.sum(), 42 if name == "frames" else 320)
                or len(length) != len(ids)
                or np.any(length < 1)
                or not np.isfinite(frames).all()
            ):
                raise ValueError("Invalid audio cache shape")
            yield i, length, frames


def moments(rows, groups, ledger):
    stats = {q: [0, np.zeros(320), np.zeros((320, 320))] for q in FOLDS}
    lengths = np.empty(len(rows), dtype=np.int32)
    for i, n, x in blocks("train", rows, "ticks", ledger):
        lengths[i : i + len(n)] = n
        for q, mask in groups.items():
            use = np.repeat(mask[i : i + len(n)], n)
            block = x[use].astype(np.float64)
            total = stats[q]
            total[0] += len(block)
            total[1] += block.sum(0)
            total[2] += block.T @ block
    return stats, lengths


def pca(n, linear, gram, width):
    center = linear / n
    cov = gram / n - np.outer(center, center)
    scale = np.sqrt(np.maximum(1e-8, np.diag(cov)))
    values, axes = np.linalg.eigh(cov / scale[None, :] / scale[:, None])
    if not np.isfinite(values).all() or values[-width] <= 0:
        raise ValueError("Invalid PCA projection")
    directions = axes[:, -width:][:, ::-1].copy()
    direction_sign = np.sign(directions[np.argmax(np.abs(directions), axis=0), np.arange(width)])
    directions *= direction_sign / np.sqrt(values[-width:][::-1])
    return (
        center.astype(np.float32),
        (directions / scale[:, None]).astype(np.float32),
        float(values[-width:].sum() / values.sum()),
    )


def project(part, rows, group, ledger, projection=None):
    if group and part == "dev":
        raise ValueError("Development may only use all training data")
    kinds = ("frames",) if projection is None else ("ticks", "chunk320")
    size = 42 if projection is None else WIDTH
    features = {kind: np.empty((len(rows), 5, size), np.float32) for kind in kinds}
    lengths = np.empty(len(rows), dtype=np.int32)
    for i, n, x in blocks(part, rows, kinds[0], ledger):
        lengths[i : i + len(n)] = n
        if projection is not None:
            center, transform = projection
            x = (x - center) @ transform
        for kind in kinds:
            features[kind][i : i + len(n)] = sequence_features(
                x, n, stride=STRIDE if kind == "chunk320" else 1
            )
    files = {}
    for kind, values in features.items():
        path = bytes_path(part, kind, group)
        files[path.name] = written(path, values)
    return lengths, files


def prepare():
    train, dev = summary()
    keys = identities(train)
    subsets = {}
    groups = {}
    for q in FOLDS:
        fit, held = divide(train, q, keys)
        groups[q] = np.zeros(len(train), bool)
        groups[q][fit] = True
        subsets[q] = {"fit": len(fit), "held": len(held), "excluded": len(train) - len(fit) - len(held)}
    ledger = {}
    supplied = np.concatenate([length for _, length, _ in blocks("dev", dev, "frames", ledger)])
    swaps = controls(dev, supplied)
    save(OUT / "controls.json", encode(swaps))
    changed = {k: sum(v) for k, v in swaps["changed"].items()}
    del swaps
    stats, train_length = moments(train, groups, ledger)
    parts = {}
    lengths = {}
    for part, items in zip(PARTS, (train, dev), strict=True):
        n, files = project(part, items, 0, ledger)
        if part == "train" and not np.array_equal(n, train_length):
            raise ValueError("Training tick lengths disagree")
        files["lengths.npy"] = written(CACHE / part / "lengths.npy", n)
        lengths[part] = n
        parts[part] = {"n": len(n), "ticks": int(n.sum()), "files": files}
    for q in FOLDS:
        center, transform, ratio = pca(*stats[q], WIDTH)
        subsets[q].update(
            variance=ratio,
            fit_ticks=stats[q][0],
            center=written(CACHE / f"center{q}.npy", center),
            transform=written(CACHE / f"transform{q}.npy", transform),
        )
        for part, items in zip(PARTS, (train, dev), strict=True):
            if q and part == "dev":
                continue
            n, files = project(part, items, q, ledger, (center, transform))
            if not np.array_equal(n, lengths[part]):
                raise ValueError("Audio alignment changed")
            parts[part]["files"].update(files)
    if not np.array_equal(supplied, lengths["dev"]):
        raise ValueError("Control lengths changed")
    save(OUT / "inputs.json", encode(ledger))
    return {
        "protocol": PIN,
        "code": code(
            ["mapaction_data", "mapaction_audio", "maptask_context", "maptask_context_cache", "maptask_eval"]
        ),
        "parts": parts,
        "folds": subsets,
        "sources": checksum(OUT / "inputs.json"),
        "controls": checksum(OUT / "controls.json"),
        "changed": changed,
    }


if __name__ == "__main__":
    start = perf_counter()
    result = prepare()
    save(SOURCE, encode(result))
    report(
        start,
        sha256=checksum(SOURCE),
        folds={k: (v["fit"], v["held"], v["variance"]) for k, v in result["folds"].items()},
        changed=result["changed"],
    )
