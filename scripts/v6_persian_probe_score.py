from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_persian_fit as study
from scripts import v6_persian_score as prior
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

source = study.source
data = source.data
RULE = study.CFG["endpoint"]


def analyze(x, y, a):
    if (
        not y.size
        or y.ndim != 1
        or y.dtype.kind not in "iu"
        or not np.array_equal(np.unique(y), np.arange(6))
        or a.shape != y.shape
        or a.dtype.kind not in "iu"
        or not np.array_equal(np.unique(a), np.arange(len(np.unique(a))))
        or x.dtype != np.float32
        or x.shape != (3, len(y), 6)
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
        or not np.allclose(x.sum(-1), 1, rtol=0, atol=2e-6)
    ):
        raise ValueError("Missing or invalid six-way supervised forecasts")
    classes = x.argmax(-1)
    confusion = np.stack(
        [np.bincount(6 * y + pred, minlength=36).reshape(6, 6) for pred in classes]
    )
    support = confusion.sum(2)
    hits = confusion.diagonal(axis1=-2, axis2=-1)
    recalls = hits / support
    denom = support + confusion.sum(1)
    f1 = (2 * hits / denom * support).sum(1) / len(y)
    assigned = x[:, np.arange(len(y)), y].astype(np.float64)
    loss = -np.log(assigned.clip(min=np.finfo(np.float32).tiny))
    right = classes == y
    counts = np.zeros((len(np.unique(a)), 6, 2), np.float64)
    np.add.at(counts[:, :, 0], (a, y), 1)
    np.add.at(counts[:, :, 1], (a, y), right.mean(0))
    totals = counts.sum(1)
    result = {
        "accuracy": float(right.mean()),
        "nll": float(loss.mean()),
        "wf1": float(f1.mean()),
        "uar": float(recalls.mean()),
        "seed_uar": recalls.mean(1).tolist(),
        "seed_accuracy": right.mean(1).tolist(),
        "speaker_accuracy": float((totals[:, 1] / totals[:, 0]).mean()),
        "confusion": confusion.sum(0).tolist(),
        "recall": recalls.mean(0).tolist(),
        "zero_probabilities": int((assigned == 0).sum()),
    }
    return result, counts


def compare(main, other, weights):
    a, left = main
    b, right = other
    support = left[:, :, 0]
    if (
        not np.array_equal(support, right[:, :, 0])
        or weights.ndim != 2
        or not len(weights)
        or weights.shape[1] != len(left)
        or weights.dtype.kind not in "iu"
        or weights.min() < 0
        or not np.all(weights.sum(axis=1) == len(left))
    ):
        raise ValueError("Unmatched speakers or labels")
    denominator = weights @ support
    if denominator.min() == 0:
        raise ValueError("Missing class in speaker draw")
    gains = left[:, :, 1] - right[:, :, 1]
    values = (weights @ gains / denominator).mean(1)
    diff = a["uar"] - b["uar"]
    if not np.isclose((gains.sum(0) / support.sum(0)).mean(), diff, atol=1e-11, rtol=0):
        raise ValueError("UAR does not match per-speaker observations")
    return {
        "delta": diff,
        "interval": np.quantile(values, RULE["uncertainty"]["quantiles"]).tolist(),
        "seed": (np.array(a["seed_uar"]) - b["seed_uar"]).tolist(),
        **{k: a[k] - b[k] for k in ("accuracy", "speaker_accuracy", "wf1", "nll")},
    }


def passed(row):
    return (
        row["delta"] >= RULE["threshold"]
        and row["interval"][0] > 0
        and len(row["seed"]) == 3
        and min(row["seed"]) > 0
    )


def evaluate(entries, forecasts, mode):
    splits = study.probe.folds(entries, mode)
    test = np.concatenate([fold[2] for fold in splits])
    if len(np.unique(test)) != len(test) or (mode != "provided" and len(test) != len(entries)):
        raise ValueError("Out-of-fold rows require unique complete coverage")
    labels = np.array([data.AXES.index(e.label) for e in entries])
    speakers = np.array([e.speaker for e in entries])
    actors, a = np.unique(speakers[test], return_inverse=True)
    results = {}
    for arm in study.CFG["arms"]:
        for values, fold in zip(forecasts[arm], splits, strict=True):
            study.validate(values, fold)
        probs = np.concatenate([v["prob"] for v in forecasts[arm]], axis=1)
        results[arm] = analyze(probs, labels[test], a)
    if set(results) != set(forecasts):
        raise ValueError("Wrong representation list")
    reference = results["gated"]
    cfg = RULE["uncertainty"]
    weights, rejected = prior.draws(reference[1][:, :, 0], cfg["draws"], cfg["seed"])
    comparisons = {
        k: compare(reference, other, weights) for k, other in results.items() if k != "gated"
    }
    return {
        "sample_count": len(test),
        "by_class": np.bincount(labels[test], minlength=6).tolist(),
        "speakers": len(actors),
        "folds": [
            {
                "support": [np.bincount(labels[ids], minlength=6).tolist() for ids in held],
                "speakers_by_role": [len(np.unique(speakers[ids])) for ids in held],
                "shared_fit_test_speakers": len(set(speakers[held[0]]) & set(speakers[held[2]])),
            }
            for held in splits
        ],
        "order": data.fingerprint(test),
        "models": {name: values[0] for name, values in results.items()},
        "gated_minus": comparisons,
        "bootstrap_resampled": rejected,
        "draw_hash": data.fingerprint(weights),
        "passed": passed(comparisons["mv_wide"]) if mode == RULE["protocol"] else None,
    }


def report():
    proof = committed(source.PRED)
    entries, forecasts, predictions = study.collect()
    if proof != predictions:
        raise ValueError("Verify all frozen probes before grading")
    values = {mode: evaluate(entries, forecasts[mode], mode) for mode in study.CFG["protocols"]}
    return {
        "source": digest(source.PRED),
        "protocol": digest(source.PLAN),
        "code": sha(Path(__file__).resolve().relative_to(Path.cwd())),
        "order": list(data.ROLES),
        "metrics": values,
        "paper": study.CFG["paper"],
        "seen_earlier": len(entries),
        "paired_uncertainty": RULE["uncertainty"],
        "passed": values[RULE["protocol"]]["passed"],
        "scale_claim": False,
        "deploy": False,
    }


def main(verify):
    result = report()
    if verify:
        if result != committed(source.RESULT):
            raise ValueError("Supervised comparisons changed")
    else:
        write_once(source.RESULT, result)
    print(result["passed"], digest(source.RESULT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(parser.parse_args().verify)
