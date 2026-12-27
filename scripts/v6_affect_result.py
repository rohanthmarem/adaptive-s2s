import argparse
from pathlib import Path

import numpy as np

from scripts.v6_cache import digest
from scripts.v6_final import (
    CORPORA,
    LOCK,
    PROTOCOL,
    REFERENCE,
    SCORER,
    WORK,
    check,
    gate,
    lock,
    read,
)

DRAWS = PROTOCOL["uncertainty"]["draws"]
SEED = 20261226
TEST = WORK / "final" / "test.json"


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def compare(scores, draws, primary):
    return {
        n: {
            "delta": scores[primary] - scores[n],
            "ci95": interval(draws[primary] - draws[n]),
        }
        for n in draws
        if n != primary
    }


def paired_summary(data, primary, controls, rng):
    rows = data["models"]
    group = rows[primary]["by_speaker"]
    ids = sorted(group)
    n = data["n"]
    sizes = np.array([group[i][1] for i in ids])
    if len(ids) != data["speakers"] or not ids or sizes.sum() != n or min(sizes) < 1:
        raise ValueError("Incomplete test speakers")
    index = rng.integers(0, len(ids), size=(DRAWS, len(ids)))
    divisor = sizes[index].sum(axis=1)
    draws = {}
    hits = {}
    scores = {}
    for name in (primary, *controls):
        row = rows[name]
        by = row["by_speaker"]
        if set(by) != set(ids) or not np.array_equal([by[k][1] for k in ids], sizes):
            raise ValueError("Mismatched speakers")
        h = np.array([by[k][0] for k in ids])
        if (
            not np.array_equal(h, h.astype(int))
            or np.any(h < 0)
            or np.any(h > sizes)
            or h.sum() != row["correct"]
            or h.sum() / n != row["accuracy"]
        ):
            raise ValueError("Inconsistent counts")
        hits[name] = h
        scores[name] = row["accuracy"]
        draws[name] = h[index].sum(axis=1) / divisor
    differences = compare(scores, draws, primary)
    for name, r in differences.items():
        r.update(
            wins=int((hits[primary] > hits[name]).sum()),
            losses=int((hits[primary] < hits[name]).sum()),
        )
    return {
        "n": n,
        "speakers": len(ids),
        "accuracy": scores,
        "correct": {k: int(h.sum()) for k, h in hits.items()},
        "primary_ci95": interval(draws[primary]),
        "ci95": {k: interval(v) for k, v in draws.items()},
        "comparisons": differences,
    }, draws


def average(parts, primary):
    scores = {
        k: float(np.mean([a["accuracy"][k] for a, _ in parts])) for k in parts[0][1]
    }
    draws = {k: np.mean([d[k] for _, d in parts], axis=0) for k in scores}
    return {
        "accuracy": scores,
        "primary_ci95": interval(draws[primary]),
        "ci95": {k: interval(v) for k, v in draws.items()},
        "comparisons": compare(scores, draws, primary),
    }


def merge(parts):
    if not parts:
        raise ValueError("Missing test shards")
    names = [k for part in parts for k in part["runs"]]
    if len(names) != len(set(names)) or any(not part["runs"] for part in parts):
        raise ValueError("Missing or duplicate model")

    def combine(values, field=None):
        first = values[0]
        if not all(isinstance(v, dict) for v in values):
            if any(v != first for v in values):
                raise ValueError("Inconsistent paired test values")
            return first
        if field not in ("runs", "models", "differences") and any(
            set(v) != set(first) for v in values
        ):
            raise ValueError("Changed test schema")
        return {
            k: combine([v[k] for v in values if k in v], k)
            for k in dict.fromkeys(k for v in values for k in v)
        }

    return combine(parts)


def assemble(root):
    frozen = check()
    parts = []
    for spec in frozen["checkpoints"].values():
        path = root / spec["tag"] / "test.json"
        item = read(path)
        if (
            list(item["runs"]) != [spec["tag"]]
            or item["runs"][spec["tag"]]["sha"] != spec["sha256"]
        ):
            raise ValueError("Unverified evaluation shard")
        for subset, data in item["paired"].items():
            if (
                not {spec["tag"] + suffix for suffix in ("", "_heard", "_balanced")}
                <= data["models"].keys()
            ):
                raise ValueError(f"Incomplete {subset} predictions")
        parts.append(item)
    TEST.parent.mkdir(exist_ok=True, parents=True)
    lock(TEST, merge(parts))


def report():
    frozen = check()
    reference = read(REFERENCE)
    source = read(TEST)
    models = {r["tag"]: r["sha256"] for r in frozen["checkpoints"].values()}
    if (
        source["split"] != "test"
        or source["base_sha"] != reference["v5"]
        or models != {tag: r["sha"] for tag, r in source["runs"].items()}
    ):
        raise ValueError("Unexpected test selection")
    primary = frozen["primary"]
    alternatives = [m for m in models if m != primary]
    controls = [
        "v5_raw",
        "v5_calibrated",
        "v5_balanced",
        "causal",
        "emotion2vec",
        *alternatives,
    ]
    rng = np.random.default_rng(SEED)
    parts = {}
    for k in (*CORPORA, "cremad_agreed"):
        parts[k] = paired_summary(source["paired"][k], primary, controls, rng)
    listener = primary + "_balanced"
    heard, _ = paired_summary(
        source["paired"]["cremad_listener_majority"],
        listener,
        [
            "v5_calibrated",
            "v5_heard",
            "v5_balanced",
            *[m + "_balanced" for m in alternatives],
        ],
        rng,
    )
    actual = {}
    base = {}
    for k in CORPORA:
        counts = parts[k][0]["accuracy"]
        actual[k] = counts[primary]
        base[k] = counts["v5_raw"]
        if any(source["runs"][m]["actor"][k]["WA"] != counts[m] for m in models):
            raise ValueError("Inconsistent actor evaluation")
    return {
        "primary": primary,
        "models": models,
        "lock": digest(LOCK),
        "test": digest(TEST),
        "evaluator": digest(SCORER),
        "seed": SEED,
        "draws": DRAWS,
        "bootstrap": "speaker_within_corpus",
        "gate": gate(actual, base),
        "acted": {k: p[0] for k, p in parts.items()},
        "mean": average([parts[k] for k in CORPORA], primary),
        "perceived": heard,
        "listener_controls": {
            k: source[k]["cremad"]["listener_majority"]
            for k in ("v5_calibrated", "v5_balanced", "v5_heard")
        },
        "listener": {
            k: v["calibrated"]["cremad"]["listener_majority"]
            for k, v in source["runs"].items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WORK / "affect_test.json")
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    if args.parts:
        assemble(args.parts)
    result = report()
    lock(args.out, result)
    print(result["primary"], result["gate"], result["mean"]["accuracy"])
