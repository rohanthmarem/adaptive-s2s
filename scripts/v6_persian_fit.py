from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_language_fit as original
from scripts import v6_persian_probe as probe
from scripts import v6_persian_teacher as source
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

CFG = source.CFG
HERE = Path(__file__).resolve().relative_to(Path.cwd())
SCRIPTS = (HERE, Path(probe.__file__).resolve().relative_to(Path.cwd()))
SEEDS = CFG["fit"]["seed"]
CLASSES = len(source.data.AXES)
ROOT = source.ROOT / "folds"


def fit_all(features, labels, fold):
    train, valid, test = fold
    if (
        features.ndim != 2
        or features.dtype != np.float32
        or not features.shape[1]
        or not np.isfinite(features).all()
        or labels.shape != (len(features),)
        or labels.dtype.kind not in "iu"
        or any(i.ndim != 1 or i.dtype.kind not in "iu" or not i.size for i in fold)
        or not np.array_equal(np.sort(np.concatenate(fold)), np.arange(len(features)))
    ):
        raise ValueError("Each utterance must have one role and one vector")
    visible = np.r_[train, valid]
    if labels[visible].min() < 0 or labels[visible].max() >= CLASSES:
        raise ValueError("Invalid training or validation targets")
    target = torch.full((len(features),), -1, dtype=torch.int64)
    target[visible] = torch.as_tensor(labels[visible], dtype=torch.int64)
    matrix = original.FrameSet(
        torch.from_numpy(features), torch.ones(len(features), dtype=torch.int64)
    )
    results = []
    selection = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        epoch, correct, probs = original.train(matrix, target, fold, CLASSES, rng)
        results.append(probs.numpy())
        selection.append((epoch, correct))
    return {"prob": np.stack(results), "test": test, "selection": np.asarray(selection, np.int64)}


def validate(values, fold):
    if set(values) != {"prob", "test", "selection"}:
        raise ValueError("Expected probabilities and validation choices")
    _, valid, held = fold
    p = values["prob"]
    fit = values["selection"]
    if (
        values["test"].dtype != np.int64
        or not np.array_equal(values["test"], held)
        or fit.dtype != np.int64
        or fit.shape != (len(SEEDS), 2)
        or min(fit[:, 0]) < 1
        or max(fit[:, 0]) > CFG["fit"]["recipe"]["epochs"]
        or min(fit[:, 1]) < 0
        or max(fit[:, 1]) > len(valid)
        or p.shape != (len(SEEDS), len(held), CLASSES)
        or p.dtype != np.float32
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or not np.allclose(p.sum(-1), 1, atol=2e-6, rtol=0)
    ):
        raise ValueError("Unexpected trial output")


def record(path, meta, fold, factory=None):
    if path.is_symlink() or path.with_suffix(".json").is_symlink():
        raise ValueError("Unexpected trial link")
    read = source.causal.pool.audio.block
    values = read(path, meta, factory is not None)
    if values is None:
        result = factory()
        validate(result, fold)
        save(path, meta, result)
        values = read(path, meta, False)
        if any(not np.array_equal(v, values[k]) for k, v in result.items()):
            raise ValueError("Stored probabilities differ from the classifier")
    validate(values, fold)
    return values, digest(path)


def marker():
    return {
        "implementation": {str(p): sha(p) for p in SCRIPTS},
        "protocol": digest(source.PLAN),
        "features": digest(source.FEATURES),
        "order": committed(source.data.MANIFEST)["inputs"]["order"],
    }


def estimate(arrays, fields, labels, fold):
    x = probe.project(arrays, fields, fold[0])
    return fit_all(x, labels, fold)


def collect(deadline=None, refit=False):
    if deadline is not None and (source.PRED.exists() or source.RESULT.exists()):
        raise ValueError("No training after sealing the predictions")
    arrays, rows, proof = source.views()
    if proof != committed(source.FEATURES):
        raise ValueError("Reproduce teacher observations first")
    start = time.monotonic()
    inputs = marker()
    labels = np.array([source.data.AXES.index(row.label) for row in rows])
    runs = {}
    held = {}
    count = 0
    for mode in CFG["protocols"]:
        runs[mode] = {}
        held[mode] = {}
        folds = probe.folds(rows, mode)
        for arm, fields in CFG["arms"].items():
            runs[mode][arm] = []
            held[mode][arm] = []
            for i, fold in enumerate(folds):
                file = ROOT / mode / arm / f"{i:02d}.npz"
                spec = inputs | {
                    "mode": mode,
                    "arm": arm,
                    "number": i,
                    "indices": list(map(source.data.fingerprint, fold)),
                }
                missing = not file.exists() and not file.with_suffix(".json").exists()
                if deadline is not None and missing and time.monotonic() >= deadline:
                    print("Paused", count, mode, arm, i, flush=True)
                    return None

                def run(names=fields, split=fold):
                    return estimate(arrays, names, labels, split)

                values, key = record(file, spec, fold, run if deadline is not None else None)
                if refit and i == 0:
                    repeat = run()
                    if any(not np.array_equal(v, values[k]) for k, v in repeat.items()):
                        raise ValueError("Refitted probe differs")
                count += 1
                runs[mode][arm].append(
                    {
                        "hash": key,
                        "held": len(fold[2]),
                        "validation": len(fold[1]),
                        "fit": len(fold[0]),
                        "selection": values["selection"].tolist(),
                    }
                )
                held[mode][arm].append(values)
                if missing or refit and i == 0:
                    print(count, mode, arm, i, round(time.monotonic() - start, 2), flush=True)
    required = sum(c["n"] for c in CFG["protocols"].values()) * len(CFG["arms"])
    if count != required or marker() != inputs:
        raise ValueError("Incomplete probes or altered sources")
    return (
        rows,
        held,
        {"inputs": inputs, "folds": count, "fits": count * len(SEEDS), "trials": runs},
    )


def main(command, seconds):
    if command == "fit":
        if seconds < 1:
            raise ValueError("Specify a positive fitting budget")
        output = collect(time.monotonic() + seconds)
        if output is not None:
            print("Complete", output[2]["fits"])
        return
    report = collect(refit=command == "refit")[2]
    if command == "seal":
        write_once(source.PRED, report)
    elif command not in {"verify", "refit"} or committed(source.PRED) != report:
        raise ValueError("Prediction replay differs")
    print(command, report["fits"], digest(source.PRED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fit", "seal", "verify", "refit"])
    parser.add_argument("--seconds", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.command, args.seconds)
