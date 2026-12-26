import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from e2v_features import ROOT, V5, datasets, digest
from e2v_study import bootstrap, contrast

from adaptive_s2s.causal_prosody import AFFECT_LABELS


def matches(rows, corpus, listener=False):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["corpus"] != corpus:
            continue
        label = row["label_idx"]
        if listener:
            if max(row["soft_target"]) <= 0.5:
                continue
            label = int(np.argmax(row["soft_target"]))
        groups[row["speaker"], row["text"]].append((i, label))
    pairs = [(i, j, a, b) for group in groups.values() for (i, a), (j, b) in combinations(group, 2) if a != b]
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 4)


def assignment(logits, pairs):
    if not np.isfinite(logits).all():
        raise ValueError("Invalid scores")
    i, j, a, b = pairs.T
    margin = (logits[i, a] - logits[j, a]) - (logits[i, b] - logits[j, b])
    return 0.5 + np.sign(margin) * 0.5


def prediction(path, ids):
    with np.load(path) as saved:
        if not np.array_equal(ids, saved["ids"]):
            raise ValueError("Prediction file does not contain the same clips in order")
        logits = saved["calibrated"]
        if logits.shape != (len(ids), len(AFFECT_LABELS)):
            raise ValueError("Expected one full logit vector per recording")
        return logits


def evaluate(rows, pairs, systems):
    hits = {name: assignment(z, pairs) for name, z in systems.items()}
    report, draws = bootstrap([rows[i] for i in pairs[:, 0]], hits)
    report["clips"] = len(np.unique(pairs[:, :2]))
    for name in systems:
        if name != "v5":
            contrast(report, draws, name, "v5")
    report["pairs_by_label"] = {}
    labels = np.sort(pairs[:, 2:], axis=1)
    for a, b in np.unique(labels, axis=0):
        idx = (labels == [a, b]).all(1)
        key = f"{AFFECT_LABELS[a]}_{AFFECT_LABELS[b]}"
        report["pairs_by_label"][key] = {"n": int(idx.sum()), "models": {k: float(h[idx].mean()) for k, h in hits.items()}}
    return report


def run(args):
    rows, _, _ = datasets()
    split = "test" if args.test else "validation"
    active = np.array([row["split"] == split for row in rows])
    with np.load(ROOT / "causal_affect.npz") as baseline:
        if not np.array_equal([json.dumps(row["path"]) for row in rows], baseline["ids"]):
            raise ValueError("Baseline ordering changed")
        systems = {"v5": baseline["logits"][active].astype(float)}
    part = [r for r in rows if r["split"] == split]
    versions = {"v5": digest(V5)}
    for name, path in args.model:
        if name in systems or not name.isidentifier():
            raise ValueError("Each model needs a distinct identifier")
        systems[name] = prediction(Path(path), [r["id"] for r in part])
        versions[name] = digest(Path(path))
    report = {
        "split": split,
        "sources": versions,
        "control": "same actor, same transcript, different labels",
        "metric": "two-alternative label assignment by log odds, ties receive half credit",
        "resample": "speaker",
        "panels": {},
    }
    for corpus, listener in (("cremad", False), ("cremad", True), ("ravdess", False)):
        key = corpus + ("_listener" if listener else "_acted")
        panel = evaluate(part, matches(part, corpus, listener), systems)
        report["panels"][key] = panel
        print(key, panel["n"], {k: round(m["accuracy"], 4) for k, m in panel["models"].items()})
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs=2, action="append", required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
