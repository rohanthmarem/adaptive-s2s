import argparse
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from scripts import run_v6_grounded as job
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

RESULT = job.PLAN.with_name("grounded_validation.json")
SEEDS = [296311, 296312, 296313]
ARMS = {k: 3 for k in ("attention", "mean", "shuffled", "no_rule", "no_cue", "swapped")} | {
    k: 1 for k in ("ce", "base", "dpo")
}
STAGES = {"attention", "mean", "shuffled"}


def validate(scores):
    if set(scores) != set(ARMS) or any(
        a.shape != (ARMS[k], 512) or a.dtype != np.float32 or not np.isfinite(a).all()
        for k, a in scores.items()
    ):
        raise ValueError("Invalid grounded predictions")


def same_prompt(x, y):
    if x.ndim != 2 or y.shape != x.shape:
        raise ValueError("Unmatched role tables")
    return np.flatnonzero((x == y).all(1)).tolist()


def unchanged(scores, original, no_cue, swapped):
    rows = same_prompt(original, no_cue)
    if len(rows) != 64 or same_prompt(original, swapped) != rows:
        raise ValueError("Missing unchanged control prompts")
    ref = scores["attention"][:, rows]
    result = {}
    for k in ("no_cue", "swapped"):
        alt = scores[k][:, rows]
        if not np.array_equal(alt > 0, ref > 0):
            raise ValueError("Removed or exchanged absent cue changed an action")
        result[k] = {
            "cells": int(ref.size),
            "exact": int((ref == alt).sum()),
            "max_gap": float(np.abs(ref - alt).max()),
            "decision_flips": 0,
        }
    return result


def number(x):
    return type(x) in (float, int) and 0 <= x < math.inf


def training(panel):
    if set(panel) != STAGES:
        raise ValueError("Unmatched trained arms")
    for name, runs in panel.items():
        if [x["seed"] for x in runs] != SEEDS:
            raise ValueError("Incorrect seed order")
        for proof in runs:
            epochs = proof["epochs"]
            if (
                proof["pooling"] != ("mean" if name == "mean" else "attention")
                or proof["reload_exact"] is not True
                or proof["steps"] != 768
                or len(epochs) != 12
                or any(
                    x["steps"] != 64
                    or x["epoch"] != n
                    or not number(x["mean_loss"])
                    or not number(x["max_grad_norm"])
                    for n, x in enumerate(epochs, 1)
                )
                or proof["max_grad_norm"] != max(x["max_grad_norm"] for x in epochs)
            ):
                raise ValueError("Invalid training receipt")


def checked(run):
    folder = job.folder(run)
    files = {"readers.pt", "outputs.npz"}
    if (
        folder.is_symlink()
        or {p.name for p in folder.iterdir()} != files | {"complete.json", "source.json"}
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Unexpected grounded artifacts")
    meta = job.signature()
    if json.loads((folder / "source.json").read_bytes()) != meta:
        raise ValueError("Grounded input signature mismatch")
    report = json.loads((folder / "complete.json").read_bytes())
    times = report["timing"]
    if (
        report["job"] != run
        or report["study"] != job.STUDY
        or report["source"] != job.sha(folder / "source.json")
        or report["device"].find("T4") < 0
        or not report["torch"]
        or report["model_sha"] != job.BASE
        or report["unchanged"] is not True
        or report["transformers"] != meta["experiment"]["backbone"]["transformers"]
        or report["tap"] != 20
        or report["replay"] is not True
        or report["seeds"] != SEEDS
        or report["row_order"] != {k: meta["files"][k + ".npz"] for k in job.VARIANTS}
        or set(times) != {"init", "backbone", "fit", *job.VARIANTS}
        or any(not number(v) or v == 0 for v in times.values())
        or not math.fsum(times.values())
        <= report["seconds"]
        <= meta["experiment"]["runtime"]["timeout_seconds"]
        or not 0 < report["peak_bytes"] <= 16 * 2**30
        or report["outputs"] != {k: job.sha(folder / k) for k in files}
    ):
        raise ValueError("Grounded worker provenance mismatch")
    training(report["training"])
    with zipfile.ZipFile(folder / "readers.pt") as z:
        if z.testzip() is not None or not any(k.endswith("/data.pkl") for k in z.namelist()):
            raise ValueError("Missing or damaged PyTorch export")
    with np.load(folder / "outputs.npz", allow_pickle=False) as z:
        if len(z.files) != len(ARMS):
            raise ValueError("Invalid score bundle")
        scores = dict(z)
    validate(scores)

    def ids(arm):
        with np.load(job.FILES[arm + ".npz"], allow_pickle=False) as z:
            if set(z.files) != {"ids", "cue", "prior", "current"}:
                raise ValueError("Blind payload required")
            return z["ids"]

    diagnostic = unchanged(scores, *map(ids, ("original", "no_cue", "swapped")))
    return {
        "job": run,
        "record": report,
        "blind_replay": diagnostic,
        "reporter": pin(Path("scripts/v6_grounded_report.py")),
        "scoring": pin(job.PLAN.with_name("grounded_scoring_plan.json")),
        "scorer": pin(Path("scripts/v6_grounded_score.py")),
        "grammar": pin(Path("scripts/v6_reversal_metrics.py")),
        "rubric": pin(job.PLAN.with_name("reversal_rubric.json")),
    }, scores


def grade():
    seal = committed(job.PRED)
    matched, scores = checked(seal["job"])
    if matched != seal:
        raise ValueError("Evidence changed after seal")
    from scripts import v6_grounded_score as scoring

    return {"predictions": pin(job.PRED), "result": scoring.evaluate(scores)}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze")
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        lock, _ = checked(args.freeze)
        write_once(job.PRED, lock)
        print(job.sha(job.PRED), lock["blind_replay"])
    else:
        score = grade()
        if args.score:
            write_once(RESULT, score)
        elif committed(RESULT) != score:
            raise ValueError("Inexact grounded score replay")
        print(job.sha(RESULT), score["result"]["checks"])


if __name__ == "__main__":
    main()
