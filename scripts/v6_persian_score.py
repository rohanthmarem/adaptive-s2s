from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax

from scripts import v6_persian_listen as listen
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

data = listen.data
CFG = data.SPEC["score"]
LABELS = np.array(data.AXES)


def analyze(x, y, a):
    if (
        not y.size
        or y.ndim != 1
        or y.dtype.kind not in "iu"
        or a.dtype.kind not in "iu"
        or x.shape != (3, 8, len(y), 8)
        or x.dtype != np.float32
        or a.shape != y.shape
        or not np.isfinite(x).all()
        or not np.array_equal(np.unique(y), LABELS)
        or not np.array_equal(np.unique(a), np.arange(len(np.unique(a))))
    ):
        raise ValueError(
            "Expected three seeds, six classes, eight class outputs and known speakers"
        )
    targets = np.searchsorted(LABELS, y)
    restricted = x[..., LABELS].astype(np.float64)
    chosen = restricted.argmax(axis=-1)
    correct = chosen == targets
    loss = -np.take_along_axis(
        log_softmax(restricted, axis=-1), targets[None, None, :, None], axis=-1
    )[..., 0]
    confusion = np.stack(
        [
            np.bincount(targets * 6 + p, minlength=36).reshape(6, 6)
            for p in chosen.reshape(-1, len(y))
        ]
    )
    rows = confusion.sum(axis=-1)
    hits = confusion.diagonal(axis1=-2, axis2=-1)
    recall = hits / rows
    weighted = (2 * hits / (rows + confusion.sum(axis=1)) * rows).sum(axis=-1) / len(y)
    counts = np.zeros((len(np.unique(a)), 6, 2), np.float64)
    np.add.at(counts[:, :, 0], (a, targets), 1)
    np.add.at(counts[:, :, 1], (a, targets), correct.mean(axis=(0, 1)))
    totals = counts.sum(axis=1)
    summary = {
        "accuracy": float(correct.mean()),
        "uar": float(recall.mean()),
        "wf1": float(weighted.mean()),
        "nll": float(loss.mean()),
        "open": float((x.argmax(axis=-1) == y).mean()),
        "recall": recall.mean(axis=0).tolist(),
        "confusion": confusion.sum(axis=0).tolist(),
        "seed_uar": recall.reshape(3, 8, 6).mean(axis=(1, 2)).tolist(),
        "speaker_accuracy": float((totals[:, 1] / totals[:, 0]).mean()),
    }
    return summary, counts


def draws(totals, n, seed):
    if (
        totals.ndim != 2
        or totals.shape[1] != 6
        or not len(totals)
        or n < 1
        or not np.isfinite(totals).all()
        or totals.min() < 0
        or totals.sum(axis=0).min() <= 0
        or totals.sum(axis=1).min() <= 0
    ):
        raise ValueError("Incomplete bootstrap population")
    rng = np.random.default_rng(seed)
    k = len(totals)
    accepted = []
    removed = 0
    left = n
    for _ in range(128):
        weights = rng.multinomial(k, np.full(k, 1 / k), size=left)
        valid = (weights @ totals > 0).all(axis=1)
        removed += int((~valid).sum())
        accepted.append(weights[valid])
        left -= int(valid.sum())
        if not left:
            return np.concatenate(accepted), removed
    raise ValueError("Too many bootstrap draws omit a target class")


def compare(main, other, weights):
    a, c = main
    b, d = other
    if (
        not np.array_equal(c[:, :, 0], d[:, :, 0])
        or weights.shape[1] != len(c)
        or weights.dtype.kind not in "ui"
        or weights.min() < 0
        or not np.all(weights.sum(axis=1) == len(c))
    ):
        raise ValueError("Unmatched comparisons")
    total = weights @ c[:, :, 0]
    if total.min() <= 0:
        raise ValueError("Missing label in a combined speaker sample")
    delta = c[:, :, 1] - d[:, :, 1]
    diff = (weights @ delta / total).mean(axis=1)
    if not np.isclose(
        a["uar"] - b["uar"], (delta.sum(axis=0) / c[:, :, 0].sum(axis=0)).mean(), rtol=0, atol=1e-11
    ):
        raise ValueError("Actor counts do not reproduce UAR")
    return {
        "delta": a["uar"] - b["uar"],
        "interval": np.quantile(diff, CFG["uncertainty"]["percentiles"]).tolist(),
        "seed": (np.array(a["seed_uar"]) - b["seed_uar"]).tolist(),
        **{k: a[k] - b[k] for k in ("accuracy", "wf1", "nll", "open", "speaker_accuracy")},
    }


def passed(row):
    rule = CFG["gate"]
    return (
        row["delta"] >= rule["minimum"]
        and row["interval"][0] > rule["lower_above"]
        and len(row["seed"]) == 3
        and min(row["seed"]) > 0
        and row["open"] >= 0
    )


def report():
    locked = committed(data.PRED)
    if listen.capture(False) != locked:
        raise ValueError("Reproduce predictions before comparing with source labels")
    _, entries = data.selected()
    part = data.schedule(entries)
    y = np.array([e.label for e in entries], np.int32)
    models = {}
    targets = {}
    for name in listen.names():
        x = listen.read(name, locked["inputs"], locked["arrays"][name])
        listen.audit(x, part)
        models[name] = {}
        for i, key in enumerate(listen.legacy.CONTROLS):
            pair = analyze(x[:, i], y, part["actors"])
            models[name][key] = pair[0]
            if key == "self" or name == "gated":
                targets[name if key == "self" else key] = pair
    primary = targets.pop("gated")
    if set(targets) != set(CFG["other"]):
        raise ValueError("Incomplete registered comparisons")
    cfg = CFG["uncertainty"]
    weights, rejected = draws(primary[1][:, :, 0], cfg["draws"], cfg["seed"])
    differences = {k: compare(primary, values, weights) for k, values in targets.items()}
    return {
        "predictions": digest(data.PRED),
        "plan": digest(data.PLAN),
        "code": digest(Path(__file__)),
        "clips": len(entries),
        "speakers": len(primary[1]),
        "previous_overlap": len(entries),
        "duplicates_dropped": 2,
        "external_paper": CFG["paper"],
        "exposure": "listener_mix_subset",
        "scope": data.SPEC["policy"],
        "counts": primary[1][:, :, 0].sum(axis=0).astype(int).tolist(),
        "order": list(data.ROLES),
        "full_indices": list(data.AXES),
        "bootstrap_speakers": len(weights),
        "resampled": rejected,
        "draw_hash": data.fingerprint(weights),
        "models": models,
        "contrasts": differences,
        "reference": "mv_wide",
        "main": "gated",
        "passed": passed(differences["mv_wide"]),
        "scale_claim": False,
        "promote": False,
    }


def main(verify):
    result = report()
    if verify:
        if committed(data.RESULT) != result:
            raise ValueError("Changed Persian outcome")
    else:
        write_once(data.RESULT, result)
    print(result["clips"], result["passed"], digest(data.RESULT))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
