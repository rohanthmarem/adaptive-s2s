import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import speech_eq_choice as choice
from scripts import speech_eq_data as data
from scripts import speech_eq_predict as pred
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

PLAN = data.PLAN
MAIN = PLAN["primary"]
DRAWS = MAIN["draws"]
SEEDS = PLAN["evaluation"]["seeds"]
RESULT = data.DESIGN.with_name("results.json")
EXTENSION = data.DESIGN.with_name("width.json")


def binary(values, shape):
    if (
        values.shape != shape
        or values.dtype.kind not in "iu"
        or not values.size
        or values.min() < 0
        or values.max() > 1
    ):
        raise ValueError("Each decision needs a binary choice at both turns")


def labels(index):
    if digest(data.KEY) != index["key_sha"]:
        raise ValueError("Changed SpeechEQ answer key")
    key = np.asarray(json.loads(data.KEY.read_bytes()))
    binary(key, (len(index["recordings"]), 2))
    return key


def matches(array, key):
    binary(key, (len(key), 2))
    binary(array, (len(SEEDS), len(key), 2))
    return array == key


def outcome(hit):
    both = hit.all(-1)
    n = int(hit[:, :, 0].sum())
    return {
        "turn4": float(hit[:, :, 0].mean()),
        "turn6": float(hit[:, :, 1].mean()),
        "trajectory": float(both.mean()),
        "turn6_if_turn4": int(both.sum()) / n if n else None,
        "seed_hits": both.sum(axis=1).tolist(),
        "dialogues": int(hit.shape[1]),
        "order_sensitive": int(np.any(hit != hit[:1], axis=(0, 2)).sum()),
    }


def interval(delta, units, draws, seed):
    _, rows, counts = np.unique(units, return_inverse=True, return_counts=True)
    n = len(counts)
    sums = np.bincount(rows, weights=delta)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    chunks = []
    for start in range(0, draws, 64):
        batch = rng.integers(n, size=(min(64, draws - start), n))
        chunks.append(sums[batch].sum(axis=1) / counts[batch].sum(axis=1))
    return np.quantile(np.concatenate(chunks), [0.025, 0.975]).tolist()


def compare(x, y, units=None, draws=DRAWS):
    a, b = (hit.all(axis=-1).mean(axis=0) for hit in (x, y))
    delta = a - b
    group = np.arange(len(delta)) if units is None else np.asarray(units)
    if group.shape != delta.shape:
        raise ValueError("Missing resampling unit")
    return {
        "n": len(a),
        "units": len(set(group.tolist())),
        "wins": int(sum(delta > 0)),
        "losses": int(sum(delta < 0)),
        "delta": float(delta.mean()),
        "interval95": interval(delta, group, draws, MAIN["seed"]),
    }


def direction(active, key):
    idx = active[:, [[3, 4], [6, 7]]]
    return np.diff(idx, axis=-1)[..., 0] * (2 * key.astype(float) - 1)


def strata(x, y, diff):
    out = {}
    cut = PLAN["controls"]["margin"]
    for key, mask in (
        ("higher", diff > 0),
        ("lower", diff < 0),
        ("equal", diff == 0),
        ("weak", np.abs(diff) < cut),
        ("strong", np.abs(diff) >= cut),
    ):
        out[key] = {"n": int(mask.sum())}
        if mask.any():
            out[key].update(
                candidate=float(x[:, mask].mean()), baseline=float(y[:, mask].mean())
            )
    return out


def by_category(x, y, labels):
    out = {}
    for label in sorted(set(labels)):
        mask = np.asarray(labels) == label
        a = x[:, mask].all(axis=-1)
        b = y[:, mask].all(axis=-1)
        out[label] = {
            "n": int(mask.sum()),
            "candidate": float(a.mean()),
            "baseline": float(b.mean()),
            "difference": float(a.mean() - b.mean()),
        }
    return out


def audit(records, x, y):
    out = {}
    for key in ("scenario", "context", "voice", "scale"):
        units = [meta[key] for meta in records]
        counts = Counter(units)
        out[key] = {
            "unique": len(counts),
            "largest": max(counts.values()),
            "repeated_rows": sum(n for n in counts.values() if n > 1),
        }
        if key in ("scenario", "voice"):
            out[key]["clustered"] = compare(x, y, units)
        if key in ("voice", "scale"):
            out[key]["breakdown"] = by_category(x, y, units)
    counts = Counter(tag for rec in records for tag in rec["clips"])
    out["clip_hashes"] = {"unique": len(counts), "largest": max(counts.values())}
    return out


def summarize(index, decisions, key, expanded):
    hits = {
        name: {label: matches(prediction, key) for label, prediction in arm.items()}
        for name, arm in decisions.items()
    }
    primary, policy = MAIN["model"], MAIN["policy"]
    ref, control = MAIN["baseline"]
    if expanded:
        primary, ref = "wide", "continued"
    x, y = hits[primary][policy], hits[ref][control]
    diff = direction(choice.active_index(pred.acoustics(index)), key)
    arms = pred.EXPANDED if expanded else [*pred.BASE, "probes"]
    return {
        "plan": digest(data.DESIGN),
        "prediction_lock": digest(pred.LOCK),
        "width_lock": digest(pred.EXTRA) if expanded else None,
        "scorer": digest(Path(__file__)),
        "condition": "exploratory_width" if expanded else "primary",
        "candidate": [primary, policy],
        "baseline": [ref, control],
        "trajectory": compare(x, y),
        "scores": {
            arm: {name: outcome(hit) for name, hit in hits[arm].items()} for arm in arms
        },
        "controls": {
            arm + "/" + name: compare(x, hits[arm][name])
            for arm, name in (
                (primary, "borrowed"),
                (primary, "warm_calm"),
                ("probes", "less_active"),
                ("probes", "slot_first"),
                ("joint", "situated") if expanded else ("partial9", policy),
            )
        },
        "active_index": strata(x, y, diff),
        "groups": audit(index["recordings"], x, y),
    }


def run(expanded):
    index = data.index()
    decisions = pred.locked(index)
    if expanded:
        decisions.update(pred.locked(index, True))
    result = summarize(index, decisions, labels(index), expanded)
    destination = EXTENSION if expanded else RESULT
    write_once(destination, result)
    print(destination, digest(destination), result["trajectory"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", action="store_true")
    run(parser.parse_args().width)
