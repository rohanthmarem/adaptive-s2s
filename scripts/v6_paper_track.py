import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from v6_data import WORK
from v6_paper import speaker_folds
from v6_reference import PROTOCOL, clip_folds, score

REFERENCE = "emotion2vec_base"


def paired(hits, actors, draws=10000):
    people = np.unique(actors)
    panel = np.array([hits[actors == speaker].mean(0) for speaker in people])
    samples = np.random.default_rng(20261226).integers(0, len(panel), size=(draws, len(panel)))
    means = panel[samples].mean(1)
    return [{
        "wa_ci95": np.quantile(means[:, i], [0.025, 0.975]).tolist(),
        "delta_reference_wa": float(np.mean(panel[:, i] - panel[:, 0])),
        "delta_reference_ci95": np.quantile(means[:, i] - means[:, 0], [0.025, 0.975]).tolist(),
        "better_actors": int((panel[:, i] > panel[:, 0]).sum()),
    } for i in range(panel.shape[1])]


def validate(path, model, mode, *, fold_seed=None):
    report = json.loads(path.read_text())
    if report.get("split", "clip") != mode or report["model_id"] != model:
        raise ValueError(f"Wrong paper evaluation: {path}")
    seed = PROTOCOL["paper_style"]["seed"] if fold_seed is None else fold_seed
    if report["fold_seed"] != seed or report["head_seed"] != 42 or report["epochs"] != 100:
        raise ValueError("Changed paper-style readout protocol")
    with np.load(path.with_suffix(".npz")) as data:
        ids, labels, pred = (data[key] for key in ("ids", "labels", "predicted"))
    actors = np.array([name.split("_")[1] for name in ids])
    if len(set(ids)) != 1440 or not np.array_equal(np.unique(actors, return_counts=True)[1], np.full(24, 60)):
        raise ValueError("Expected 60 clips from each of the 24 actors")
    if hashlib.sha256(json.dumps(ids.tolist()).encode()).hexdigest() != report["clip_hash"]:
        raise ValueError("Clip ID mismatch")
    if np.any((pred < 0) | (pred > 7)) or pred.shape != labels.shape or pred.shape != ids.shape:
        raise ValueError("Invalid or missing predictions")
    splits = speaker_folds(actors, seed) if mode == "speaker" else clip_folds(len(ids), seed)
    for (train, _, test), fold in zip(splits, report["folds"], strict=True):
        if not np.isclose(fold["WA"], np.mean(labels[test] == pred[test])):
            raise ValueError("Prediction order differs from split")
        if len(set(actors[train]) & set(actors[test])) != fold["shared_speakers"]:
            raise ValueError("Shared actor count changed")
    for k, v in score(labels, pred).items():
        if not np.isclose(v, report["pooled"][k]) or not np.isclose(report["mean"][k], np.mean([f[k] for f in report["folds"]])):
            raise ValueError("Mismatch between report and predictions")
    return report, actors, labels, pred


def track(root, mode):
    suffix = "_speaker_100.json" if mode == "speaker" else "_100.json"
    paths = {p.name.removesuffix(suffix): p for p in root.glob(f"*{suffix}") if
             (mode == "speaker" or not p.name.endswith("_speaker_100.json"))}
    rows = {}
    hits = []
    for name in [REFERENCE, *sorted(paths.keys() - {REFERENCE})]:
        report, actors, labels, pred = validate(paths[name], name, mode)
        identity = tuple(report[k] for k in ("clip_hash", "head", "optimizer", "device"))
        if name == REFERENCE:
            expected, target = identity, labels
        if identity != expected or not np.array_equal(labels, target):
            raise ValueError("Mismatched paper benchmarks")
        detail = dict(fingerprint=report["fingerprint"], source=report["source"], **report["mean"])
        if report["source"] == "conversation_pretraining":
            recipe = json.loads((root.parent / name.removesuffix("_pretrained") / "pretraining.json").read_text())
            detail.update(hours=recipe["unique_hours"], lag=recipe["lag_ticks"], config=recipe["config"],
                          epochs=len(recipe["loss"]), codes=recipe["codes_per_stream"], index_sha=recipe["index_sha"])
        hits.append(pred == target)
        rows[name] = detail
    for row, stats in zip(rows.values(), paired(np.stack(hits, axis=1), actors), strict=True):
        row.update(stats)
    return {"split": mode, "actors": 24, "clips": 1440, "shared_speakers": [f["shared_speakers"] for f in report["folds"]],
                "data": expected[0], "head": expected[1], "optimizer": expected[2], "reference": REFERENCE, "models": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=WORK / "paper")
    p.add_argument("--out", type=Path, default=Path("experiments/encoder_v6/paper_comparison.json"))
    args = p.parse_args()
    summary = {"paper": PROTOCOL["published"], "url": PROTOCOL["reference"],
               "resampling": "10000 paired draws of 24 actors with frozen out-of-fold predictions",
               "clip": track(args.root, "clip")}
    if (args.root / f"{REFERENCE}_speaker_100.json").exists():
        summary["speaker"] = track(args.root, "speaker")
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for name, r in summary["clip"]["models"].items():
        print(name, round(r["WA"], 4), np.round(r["delta_reference_ci95"], 4))
