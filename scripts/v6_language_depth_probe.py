from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_language_data as data
from scripts import v6_language_depth as study
from scripts import v6_language_fit as fit
from scripts.v6_cache import digest
from scripts.v6_language_score import stats
from scripts.v6_nv_hold import write_once
from scripts.v6_persian_probe import project
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

ARMS = study.SPEC["features"]["views"]
DESIGN = study.SPEC["evaluation"]
RANK = DESIGN["representation"]["rank"]
MODES = (DESIGN["primary_split"], DESIGN["diagnostic"])
SEEDS = DESIGN["splits"]["seeds"]
PRIMARY = DESIGN["primary"]
ROOT = study.ROOT / "probes"
PRED = study.PLAN.with_name("language_depth_predictions.json")
REPLAY = study.PLAN.with_name("language_depth_replay.json")
OUT = study.PLAN.with_name("language_depth_test.json")


def partitions():
    return itertools.product(study.CORPORA, ARMS, MODES, SEEDS)


def cohort(name):
    records = data.read(name)
    if data.identity(records) != committed(study.INVENTORY)["cohorts"][name]["order"]:
        raise ValueError("Evaluation row mismatch")
    return np.array([x[2] for x in records]), np.array([x[1] for x in records])


def geometry(sources, arm, train):
    values = project(sources, ARMS[arm], train, RANK)
    return fit.FrameSet(
        torch.from_numpy(values), torch.ones(len(values), dtype=torch.long)
    )


def predict(sources, y, groups, arm, mode, seed, first=False):
    torch.manual_seed(fit.RECIPE["init"])
    rng = torch.Generator().manual_seed(fit.RECIPE["init"])
    truth = torch.from_numpy(y)
    held = []
    reports = []
    probs = []
    for train, valid, test in data.folds(groups, seed, mode):
        matrix = geometry(sources, arm, train)
        epoch, correct, output = fit.train(
            matrix, truth, (train, valid, test), int(y.max()) + 1, rng
        )
        reports.append([epoch, correct, len(valid), len(test)])
        held.append(test)
        probs.append(output.numpy())
        if first:
            break
    return {
        "probs": np.concatenate(probs),
        "fit": np.array(reports),
        "held": np.concatenate(held),
    }


def validate(record, y, groups, mode, seed):
    if set(record) != {"probs", "fit", "held"}:
        raise ValueError("Malformed prediction")
    reports = record["fit"]
    probabilities = record["probs"]
    splits = list(data.folds(groups, seed, mode))
    if (
        reports.shape != (len(splits), 4)
        or reports.dtype != np.int64
        or (reports[:, 0] < 1).any()
        or (reports[:, 0] > fit.RECIPE["epochs"]).any()
        or (reports[:, 1] < 0).any()
        or (reports[:, 1] > reports[:, 2]).any()
        or not np.array_equal(reports[:, 2:], [[len(v), len(t)] for _, v, t in splits])
        or record["held"].dtype != np.int64
        or not np.array_equal(record["held"], np.concatenate([t for _, _, t in splits]))
        or probabilities.shape != (len(y), int(y.max()) + 1)
        or probabilities.dtype != np.float32
        or not np.isfinite(probabilities).all()
        or probabilities.min() < 0
        or probabilities.max() > 1
        or not np.allclose(probabilities.sum(axis=1), 1, atol=2e-6, rtol=0)
    ):
        raise ValueError("Changed class probabilities, order or validation evidence")


def check_replay(full, first):
    n = int(full["fit"][0, 3])
    for k in full:
        expected = full[k][: (1 if k == "fit" else n)]
        if first[k].dtype != expected.dtype or not np.array_equal(first[k], expected):
            raise ValueError("First fold failed exact replay")


def protocol():
    study.guard()
    if fit.PROTOCOL != DESIGN["splits"] or any(
        DESIGN["learner"][k] != v for k, v in fit.RECIPE.items() if k != "type"
    ):
        raise ValueError("Readout mismatch")
    return {
        "seal": sha(study.SEAL),
        "code": sha(Path("scripts/v6_language_depth_probe.py")),
        "checks": {key: sha(study.verification(key)) for key in study.SPLIT},
    }


def path_for(name, arm, mode, seed):
    return ROOT / name / arm / mode / f"{seed}.npz"


def run(stage, seconds):
    start = time.monotonic()
    meta = protocol()
    expected = committed(PRED) if stage in ("replay", "score", "check") else None
    if expected is not None and expected["identity"] != meta:
        raise ValueError("Experiment lock changed")
    if stage in ("score", "check"):
        approval = committed(REPLAY)
        if approval != {
            "predictions": digest(PRED),
            "exact_first_folds": len(expected["outputs"]),
        }:
            raise ValueError("Unverified replays")
    manifest = {}
    outcomes = {}
    current = None
    for name, arm, mode, seed in partitions():
        if name != current:
            sources = study.verified(name)
            y, groups = cohort(name)
            current = name
        path = path_for(name, arm, mode, seed)
        identity = meta | {"corpus": name, "arm": arm, "mode": mode, "seed": seed}
        key = path.relative_to(ROOT).as_posix()
        if expected is not None and expected["outputs"][key] != digest(path):
            raise ValueError("Changed sealed predictions")
        if (
            stage == "predict"
            and not path.exists()
            and time.monotonic() - start >= seconds
        ):
            return {"paused": True, "complete": len(manifest)}
        make = None
        if stage == "predict":
            make = lambda s=sources, y=y, g=groups, a=arm, m=mode, t=seed: predict(
                s, y, g, a, m, t
            )
        record = study.block(path, identity, make, False)
        validate(record, y, groups, mode, seed)
        manifest[key] = digest(path)
        if stage == "replay":
            check_replay(
                record, predict(sources, y, groups, arm, mode, seed, first=True)
            )
        if stage in ("score", "check"):
            labels = record["probs"].argmax(axis=1)[np.argsort(record["held"])]
            outcomes.setdefault((name, mode, arm), []).append(labels)
        if stage in ("predict", "replay") and len(manifest) % len(SEEDS) == 0:
            print(
                stage,
                name,
                arm,
                mode,
                len(manifest),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    lock = {"identity": meta, "outputs": manifest}
    if expected is not None and lock != expected:
        raise ValueError("Incomplete prediction coverage")
    if stage == "freeze":
        write_once(PRED, lock)
    if stage == "replay":
        write_once(
            REPLAY, {"predictions": digest(PRED), "exact_first_folds": len(manifest)}
        )
    if stage in ("score", "check"):
        report = summarize(outcomes)
        if stage == "check" and report != committed(OUT):
            raise ValueError("Recomputed scores differ")
        if stage == "score":
            write_once(OUT, report)
        print(digest(OUT), flush=True)
    return {
        "stage": stage,
        "parts": len(manifest),
        "seconds": round(time.monotonic() - start, 2),
    }


def metrics(y, forecasts, groups):
    results = [stats(y, p, groups) for p in forecasts]
    return {
        "mean": {k: float(np.mean([r[k] for r in results])) for k in results[0]},
        "seed_UA": [r["UA"] for r in results],
    }


def interval(values):
    low, high = np.quantile(values, DESIGN["uncertainty"]["pointwise"])
    return {"low": float(low), "high": float(high)}


def contrast(y, groups, a, b):
    delta = (a == y).astype(float) - (b == y)
    counts = np.bincount(y)
    per_class = np.eye(len(counts))[y]
    by_person = np.equal.outer(np.unique(groups), groups).astype(float)
    totals = by_person @ per_class
    gains = by_person @ (per_class * delta.mean(0)[:, None])
    contributions = (gains / counts).mean(axis=1)
    total = contributions.sum()
    seeds = (delta @ per_class / counts).mean(axis=1)
    config = DESIGN["uncertainty"]
    n = len(totals)
    indices = np.random.default_rng(config["seed"]).integers(
        n, size=(config["bootstrap"], n)
    )
    fixed = contributions[indices].sum(1)
    omitted = (total - contributions) * n / (n - 1)
    covered = totals[indices].sum(1)
    valid = (covered > 0).all(1)
    if not valid.any():
        raise ValueError("No resample covers all classes")
    varying = (gains[indices].sum(1)[valid] / covered[valid]).mean(1)
    return {
        "gain": float(total),
        "WA_gain": float(delta.mean()),
        **interval(fixed),
        "resampled": {"valid": int(valid.sum()), **interval(varying)},
        "wins": int((contributions > 1e-12).sum()),
        "losses": int((contributions < -1e-12).sum()),
        "ties": int((np.abs(contributions) <= 1e-12).sum()),
        "positive_seeds": int((seeds > 1e-12).sum()),
        "min_seed": float(seeds.min()),
        "max_seed": float(seeds.max()),
        "omitted_fixed_min": float(omitted.min()),
        "omitted_fixed_max": float(omitted.max()),
    }


def passes(records):
    gate = DESIGN["gate"]
    return all(
        records[key]["gain"] >= gate["min_gain"] and records[key]["WA_gain"] >= 0
        for key in gate["baseline"]
    ) and all(
        records[key]["low"] > 0 and records[key]["resampled"]["low"] > 0
        for key in gate["baseline"] + gate["depth"]
    )


def summarize(outcomes):
    corpora = {}
    for name in study.CORPORA:
        y, groups = cohort(name)
        corpora[name] = {}
        for mode in MODES:
            predictions = {k: np.stack(outcomes[name, mode, k]) for k in ARMS}
            if any(yhat.shape != (len(SEEDS), len(y)) for yhat in predictions.values()):
                raise ValueError("Missing classifier seed")
            scores = {k: metrics(y, p, groups) for k, p in predictions.items()}
            gaps = {
                k: contrast(y, groups, predictions[PRIMARY], p)
                for k, p in predictions.items()
                if k != PRIMARY
            }
            secondary = {
                k: contrast(y, groups, predictions["gated"], predictions[k])
                for k in ("wide", "teacher", "anchor")
            }
            corpora[name][mode] = {
                "scores": scores,
                "pair_minus": gaps,
                "gated_minus": secondary,
            }
    return {
        "study": "P88",
        "replay": sha(REPLAY),
        "corpora": corpora,
        "primary": PRIMARY,
        "speaker_gate": all(
            passes(v["speaker"]["pair_minus"]) for v in corpora.values()
        ),
        "bootstrap": DESIGN["uncertainty"],
        "matched_paper": False,
        "random_clip_diagnostic": True,
        "reused_recordings": True,
        "promotion": False,
        "deployment": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("predict", "freeze", "replay", "score", "check")
    )
    parser.add_argument(
        "--seconds", type=int, default=610, choices=range(1, 901), metavar="1..900"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(run(args.stage, args.seconds))
