from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_long_speech_readout as job
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

data = job.data
CLASSES = job.CLASSES
SPEC = data.PLAN["metrics"]
HERE = Path("scripts/v6_long_speech_score.py")
N = data.SIZE
K = len(CLASSES)


def require_truth(truth):
    if (
        truth.shape != (N,)
        or truth.dtype.kind not in "iu"
        or truth.min() < 0
        or truth.max() >= K
        or not np.all(np.bincount(truth.astype(np.int64), minlength=K) == data.SOURCE["per_class"])
    ):
        raise ValueError("Expected the complete balanced sample")


def summarize(truth, prediction, lengths):
    require_truth(truth)
    if (
        prediction.shape != (N,)
        or prediction.dtype.kind not in "iu"
        or prediction.min() < -1
        or prediction.max() >= K
        or lengths.shape != (N,)
        or lengths.dtype.kind not in "iu"
        or lengths.min() < 1
        or lengths.max() > data.MAX_TICKS * data.SAMPLES
    ):
        raise ValueError("Invalid prediction or utterance layout")
    table = np.zeros((K, K + 1), np.int64)
    np.add.at(table, (truth, prediction), 1)
    correct = prediction == truth
    support = table.sum(1)
    true = table.diagonal()
    recalls = true / support
    f1 = 2 * true / (support + table[:, :K].sum(0))
    if not np.isclose(recalls.mean(), correct.mean()):
        raise ValueError("Unbalanced recall")
    durations = []
    for ids in np.split(np.argsort(lengths, kind="stable"), 4):
        durations.append(
            {
                "n": len(ids),
                "hits": int(correct[ids].sum()),
                "min_samples": int(lengths[ids[0]]),
                "max_samples": int(lengths[ids[-1]]),
                "accuracy": float(correct[ids].mean()),
            }
        )
    return {
        "accuracy": float(correct.mean()),
        "uar": float(recalls.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "recall": dict(zip(CLASSES, recalls.tolist(), strict=True)),
        "confusion": table.tolist(),
        "errors": int(table[:, -1].sum()),
        "total": N,
        "correct": int(correct.sum()),
        "duration_quartiles": durations,
    }


def draws(truth):
    require_truth(truth)
    weights = np.zeros((SPEC["draws"], N), np.int16)
    rng = np.random.default_rng(SPEC["seed"])
    for c in range(K):
        col = np.flatnonzero(truth == c)
        sampled = rng.choice(col, size=(len(weights), len(col)), replace=True)
        np.add.at(weights, (np.arange(len(weights))[:, None], sampled), 1)
    return weights


def effect(truth, first, second, weights):
    delta = (first == truth).astype(np.int16) - (second == truth).astype(np.int16)
    samples = (weights @ delta) / len(truth)
    return {
        "delta": float(delta.mean()),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
        "interval": np.quantile(samples, SPEC["interval"]).tolist(),
    }


def screen(measured, seeds):
    if len(seeds) != 3 or not np.isfinite(seeds).all():
        raise ValueError("Three seeds required")
    checks = {
        "effect_at_least_material": measured["delta"] >= SPEC["material"],
        "positive_lower_bound": measured["interval"][0] > 0,
        "three_seeds_positive": min(seeds) > 0,
    }
    if list(checks) != SPEC["descriptive_screen"]:
        raise ValueError("Unrecognized comparison")
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "seed_deltas": seeds,
        "confirmatory": False,
        "promote": False,
    }


def compare(values, truth, lengths, published):
    job.validate(values)
    weights = draws(truth)
    local, per_seed, estimates = {}, {}, {}
    for name in job.ARMS:
        choice, individual = job.choose(values[name])
        estimates[name] = choice
        per_seed[name] = (individual == truth[:, None]).mean(axis=0).tolist()
    estimates[job.PRIOR] = values["prior"].argmax(axis=1)
    for k, prediction in estimates.items():
        local[k] = summarize(truth, prediction, lengths)
    external = {k: summarize(truth, p, lengths) for k, p in published.items()}
    primary = SPEC["primary_effect"]
    effects = {}
    for key in (primary, *SPEC["secondary_effects"]):
        left, right = key.split("_minus_")
        effects[key] = effect(truth, estimates[left], estimates[right], weights)
    a, b = primary.split("_minus_")
    deltas = [x - y for x, y in zip(per_seed[a], per_seed[b], strict=True)]
    return {
        "local": local,
        "per_seed": per_seed,
        "published": external,
        "effects": effects,
        "screen": screen(effects[primary], deltas),
    }


def score():
    values = job.frozen()
    data.protocol()
    meta = committed(data.INPUTS)
    records = data.files()
    files = data.vab.verify_files()
    if (
        list(files.values()) != records
        or len(files) != N
        or meta["order"] != committed(data.PRED)["order"]
        or SPEC["primary_effect"] != "gated_minus_wide"
        or SPEC["speaker_ids"]
        or SPEC["draws"] != 10000
        or SPEC["interval"] != [0.025, 0.975]
        or data.PLAN["models"]["external"] != "all_published_predictions_errors_are_incorrect"
    ):
        raise ValueError("Mismatched scoring cohort or rules")
    truth, published = data.vab.observed(list(files))
    results = compare(values, truth, np.asarray(meta["samples"], np.int64), published)
    return results | {
        "plan": sha(data.DESIGN),
        "predictions": sha(data.PRED),
        "program": sha(HERE),
        "source": data.SOURCE,
        "seeds": list(job.old.views.SEEDS),
        "columns": [*CLASSES, "error"],
        "duration_order": "ascending_samples_then_manifest_index",
        "methods": SPEC,
        "status": data.PLAN["status"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    result = score()
    if args.verify:
        if result != committed(data.RESULT):
            raise ValueError("Changed long speech scores")
    else:
        write_once(data.RESULT, result)
    print("verified" if args.verify else "scored", result["screen"])
