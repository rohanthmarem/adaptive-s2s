import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_innovation as job
from scripts import v6_innovation_bank as bank
from scripts import v6_innovation_polish as panel
from scripts import v6_innovation_seal as seal
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PRED = job.PLAN.with_name("innovation_predictions.json")
K = len(bank.SPEC["labels"])
N = bank.SPEC["speakers"]


def fit(x, target, held):
    train = x[~held]
    mean = train.mean(0)
    std = np.maximum(train.std(0), bank.SPEC["train_std_floor"])
    cut = bank.SPEC["clip"]
    design = np.clip((x - mean) / std, -cut, cut)
    design -= design[~held].mean(0)
    train = design[~held]
    labels = target[~held]
    bias = labels.mean(0)
    gram = train.T @ train
    gram.flat[:: gram.shape[0] + 1] += bank.SPEC["l2"] * x.shape[1]
    weights = np.linalg.solve(gram, train.T @ (labels - bias))
    return design[held] @ weights + bias


def crossfit(features, rows, speakers=N, classes=K):
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or rows.dtype.kind not in "iu"
        or features.ndim != 2
        or not all(features.shape)
        or len(features) != len(rows)
        or min(classes, speakers) < 2
        or not np.isfinite(features).all()
        or not np.array_equal(np.unique(rows[:, 0]), np.arange(speakers))
        or not np.array_equal(np.unique(rows[:, 2]), np.arange(classes))
    ):
        raise ValueError("Incomplete out-of-speaker cohort")
    x = np.asarray(features, dtype=np.float64)
    labels = np.eye(classes)[rows[:, 2]]
    logits = np.full((len(rows), classes), np.nan)
    for i in range(speakers):
        held = rows[:, 0] == i
        if not np.all(labels[held].sum(0)) or not np.all(labels[~held].sum(0)):
            raise ValueError("Empty speaker by delivery cell")
        logits[held] = fit(x, labels, held)
    if not np.isfinite(logits).all():
        raise ValueError("Incomplete predictions")
    return logits


def check(data, rows, k=K):
    if (
        set(data) != {"logits", "speakers"}
        or data["logits"].shape != (len(rows), k)
        or data["logits"].dtype != np.float64
        or not np.isfinite(data["logits"]).all()
        or not np.array_equal(data["speakers"], rows[:, 0])
    ):
        raise ValueError("Invalid actor fold scores")


def source(arm):
    return panel.HOME / "predictions" / (arm + ".npz"), {
        "features": digest(bank.verified(arm)),
        "operator": bank.signature(arm),
        "order": digest(panel.ORDER),
        "probe": digest(Path(__file__)),
        "numpy": np.__version__,
    }


def read(arm, rows):
    path, meta = source(arm)
    if path.is_symlink() or not cached(path, meta):
        raise ValueError(f"Missing or invalid {arm} prediction")
    with np.load(path, allow_pickle=False) as data:
        check(data, rows)
        return data["logits"]


def ledger():
    seal.sealed()
    rows = panel.checked()
    proof = committed(panel.PANEL)
    if proof["duplicate_pcm"] or proof["speakers"] != N or len(rows) != bank.SPEC["n"]:
        raise ValueError("Fold integrity failure")
    records = {}
    for arm in bank.ARMS:
        read(arm, rows)
        path, meta = source(arm)
        records[arm] = {
            "bank": meta["features"],
            "logits": digest(path),
            "marker": digest(path.with_suffix(".json")),
        }
    return {
        "panel": digest(panel.PANEL),
        "training": digest(job.LOCK),
        "plan": digest(job.PLAN),
        "selection": digest(panel.RULES),
        "probe": digest(Path(__file__)),
        "count": len(rows) * len(records),
        "folds": N,
        "train_test_pcm_overlap": 0,
        "items": records,
    }


def sealed():
    locked = committed(PRED)
    if locked != ledger():
        raise ValueError("Predictions or inputs have drifted")
    return locked


def run(mode):
    if mode == "verify":
        print("verified", sealed()["count"], digest(PRED))
        return
    if mode == "replay":
        sealed()
    else:
        seal.sealed()
    rows = panel.checked()
    for arm in bank.ARMS:
        start = time.monotonic()
        path, meta = source(arm)
        if mode == "replay":
            if not np.array_equal(read(arm, rows), crossfit(bank.read(arm), rows)):
                raise ValueError(f"{arm} held predictions changed")
        elif not cached(path, meta):
            if path.exists() or PRED.exists():
                raise ValueError("Refusing to replace predictions")
            record = {"logits": crossfit(bank.read(arm), rows), "speakers": rows[:, 0]}
            check(record, rows)
            save(path, meta, record)
        print(arm, read(arm, rows).shape, round(time.monotonic() - start, 3), flush=True)
    if mode == "freeze":
        write_once(PRED, ledger())
    print(mode, digest(PRED))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "verify", "replay"))
    run(parser.parse_args().mode)
