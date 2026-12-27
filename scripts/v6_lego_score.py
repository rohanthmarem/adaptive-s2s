import argparse
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_lego as data
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

PLAN = data.PLAN
LOCK = data.DESIGN.with_name("lego_predictions.json")
RESULT = data.DESIGN.with_name("lego_eval.json")


def grouped(meta):
    calls = defaultdict(list)
    for i, item in enumerate(meta):
        rows = calls[item["call"]]
        if rows and meta[rows[-1]]["turn"] >= item["turn"]:
            raise ValueError("Repeated or out-of-order turn")
        rows.append(i)
    return [np.asarray(ids) for ids in calls.values()]


def shift(meta, values):
    shifted = np.empty_like(values)
    for ids in grouped(meta):
        shifted[ids] = values[np.roll(ids, 1)]
    return shifted


def ordered(ids, y):
    ids = ids[y[ids] >= 0]
    a, b = np.nonzero(y[ids, None] < y[ids])
    return ids[a], ids[b]


def masks(low, high, y, turn, text, duration):
    distance = np.abs(turn[high] - turn[low])
    same = (text[low] != "") & (text[low] == text[high])
    ratio = duration[high] / duration[low]
    nearby = PLAN["nearby"]
    close = np.maximum(ratio, 1 / ratio) <= nearby["duration_ratio"]
    return {
        "all": np.ones(len(low), bool),
        "anger_vs_nonanger": (y[low] < 2) & (y[high] >= 2),
        "adjacent_turns": distance == 1,
        "equal_asr": same,
        "equal_asr_within_25pct_duration": same & close,
        "nearby_length": close & (distance <= nearby["turn_gap"]),
        "non_friendly": y[low] > 0,
    }


def aggregate(rows, names, comparisons, draws):
    result = {"calls": len(rows), "pairs": sum(n for n, _ in rows)}
    if not rows:
        return result
    points = np.array([r for _, r in rows])
    rng = np.random.default_rng(PLAN["seed"])
    n = len(rows)
    means = []
    for start in range(0, draws, 64):
        idx = rng.integers(n, size=(min(64, draws - start), n))
        means.append(points[idx].mean(1))
    boot = np.concatenate(means)

    def interval(probe):
        return np.percentile(probe, [2.5, 97.5]).tolist() if n > 1 else None

    result["arms"] = {
        k: {"score": float(points[:, j].mean()), "interval95": interval(boot[:, j])}
        for j, k in enumerate(names)
    }
    result["comparisons"] = {}
    for left, right in comparisons:
        a, b = names.index(left), names.index(right)
        gap = points[:, a] - points[:, b]
        result["comparisons"][left + "-" + right] = {
            "delta": float(gap.mean()),
            "paired95": interval(boot[:, a] - boot[:, b]),
            "wins": int((gap > 0).sum()),
            "ties": int((gap == 0).sum()),
            "losses": int((gap < 0).sum()),
        }
    return result


def measure(meta, ratings, forecasts, comparisons, draws=PLAN["draws"]):
    if (
        not len(meta)
        or len(meta) != len(ratings)
        or any(
            v.shape != (len(meta),) or not np.isfinite(v).all()
            for v in forecasts.values()
        )
    ):
        raise ValueError("Incomplete call results")
    classes = {label: k for k, label in enumerate(PLAN["labels"])}
    classes.update({label: -1 for label in PLAN["discard"]})
    if not set(ratings).issubset(classes):
        raise ValueError("Unknown call state")
    y = np.array([classes[r] for r in ratings])
    turn, text, duration = (
        np.array([m[k] for m in meta]) for k in ["turn", "asr", "length"]
    )
    if not np.isfinite(duration).all() or np.any(duration <= 0):
        raise ValueError("Invalid exchange length")
    values = np.column_stack(list(forecasts.values()))
    rows = {key: [] for key in PLAN["subsets"]}
    for ids in grouped(meta):
        low, high = ordered(ids, y)
        diff = values[high] - values[low]
        correct = (diff > 0) + (diff == 0) * PLAN["ties"]
        take = masks(low, high, y, turn, text, duration)
        if set(take) != set(rows):
            raise ValueError("Unexpected call grouping")
        for k, eligible in take.items():
            if eligible.any():
                rows[k].append((int(eligible.sum()), correct[eligible].mean(0)))
    return {
        k: aggregate(r, list(forecasts), comparisons, draws) for k, r in rows.items()
    }


def prepare():
    index = data.features()
    meta = index["meta"]
    _, hashes = data.sources()
    if digest(data.ZIP) != PLAN["archive"] or any(
        digest(data.ROOT / shard["name"]) != shard["sha"] for shard in index["shards"]
    ):
        raise ValueError("Changed call inputs")
    with zipfile.ZipFile(data.ZIP) as archive:
        items = data.interactions(archive, False)
    if any(
        row | {"length": saved["length"], "rms": saved["rms"]} != saved
        for (row, _), saved in zip(items, meta, strict=True)
    ):
        raise ValueError("Unexpected call order")
    seal = {
        "plan": digest(data.DESIGN),
        "readout": digest(Path(__file__)),
        "index": digest(data.INDEX),
        "sources": hashes,
        "predictions": {},
    }
    forecasts = {}
    for arm in data.ARMS:
        path = data.ROOT / (arm + ".npz")
        with np.load(path) as saved:
            pred = saved["pred"].astype(float)
            if (
                json.loads(str(saved["inputs"])) != hashes
                or str(saved["index"]) != seal["index"]
                or pred.shape != (PLAN["clips"], 3)
                or not np.isfinite(pred).all()
            ):
                raise ValueError("Bad forecast binding")
        seal["predictions"][arm] = digest(path)
        forecasts[arm] = pred[:, 1] - pred[:, 0]
        if arm == PLAN["primary"][0]:
            forecasts["activation"] = pred[:, 1]
            forecasts["neg_valence"] = -pred[:, 0]
            forecasts["shifted"] = shift(meta, forecasts[arm])
    for key in ["length", "rms", "low_asr_confidence", "barge_in", "position"]:
        forecasts[key] = np.array(
            [m["turn" if key == "position" else key] for m in meta], float
        )
    if set(forecasts) != set(data.ARMS + PLAN["direct_controls"]):
        raise ValueError("Incomplete controls")
    return seal, meta, forecasts


def score(freeze):
    seal, meta, forecasts = prepare()
    if freeze:
        write_once(LOCK, seal)
        print(len(meta), len(grouped(meta)), digest(LOCK))
        return
    if not LOCK.is_file() or json.loads(LOCK.read_bytes()) != seal:
        raise ValueError("Freeze call predictions before scoring")
    with zipfile.ZipFile(data.ZIP) as archive:
        ratings = [r for _, r in data.interactions(archive, True)]
    primary = PLAN["primary"][0]
    metrics = measure(
        meta, ratings, forecasts, [(primary, k) for k in forecasts if k != primary]
    )
    results = {
        "plan": digest(data.DESIGN),
        "lock": digest(LOCK),
        "ratings": dict(Counter(ratings)),
        "calls": len(grouped(meta)),
        "duration_hours": sum(row["length"] for row in meta) / 3600,
        "subsets": metrics,
        "live_default": False,
    }
    write_once(RESULT, results)
    print(metrics["all"]["comparisons"]["-".join(PLAN["primary"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["freeze", "score"])
    score(parser.parse_args().step == "freeze")
