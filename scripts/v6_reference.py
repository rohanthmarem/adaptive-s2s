import argparse
import json
from pathlib import Path

import numpy as np
from e2v_features import ROOT, V4, V5, digest
from e2v_study import probe
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from v6_data import WORK, aligned

PROTOCOL = json.loads(Path("experiments/encoder_v6/protocol.json").read_text())


def clip_folds(n, seed):
    folds = np.array_split(np.random.default_rng(seed).permutation(n), 10)
    for i, test in enumerate(folds):
        valid = folds[(i + 1) % 10]
        train = np.concatenate([folds[j % 10] for j in range(i + 2, i + 10)])
        yield train, valid, test


def score(labels, pred):
    return {
        "WA": float(accuracy_score(labels, pred)),
        "UA": float(balanced_accuracy_score(labels, pred)),
        "WF1": float(f1_score(labels, pred, average="weighted")),
    }


def evaluate_folds(rows, vectors):
    seed = PROTOCOL["paper_style"]["seed"]
    y = np.array([r["label_idx"] for r in rows])
    speakers = np.array([r["speaker"] for r in rows])
    logs = []
    for train, valid, test in clip_folds(len(y), seed):
        pred, tuning = probe(vectors, y, train, valid, test)
        shared = len(set(speakers[train]) & set(speakers[test]))
        logs.append(score(y[test], pred) | tuning | {"shared_speakers": shared})
    return {"seed": seed, "n": len(y), "folds": logs,
            "mean": {k: float(np.mean([r[k] for r in logs])) for k in ("WA", "UA", "WF1")}}


def reference():
    import torch

    rows, _, teacher = aligned()
    with np.load(ROOT / "causal_affect.npz") as cache:
        logits, vectors = cache["logits"], cache["x"]
    old = torch.load(V4, weights_only=True, map_location="cpu")["weights"]
    new = torch.load(V5, weights_only=True, map_location="cpu")["weights"]
    if not all(torch.equal(w, new[k]) for k, w in old.items()):
        raise ValueError("v5 has drifted from the cached v4 encoder")
    labels = np.array([r["label_idx"] for r in rows])
    result = {"v4": digest(V4), "v5": digest(V5), "development": {}}
    for corpus, classes in (("cremad", 6), ("ravdess", 8)):
        indices = np.flatnonzero([r["corpus"] == corpus for r in rows])
        train, valid = [indices[[rows[i]["split"] == s for i in indices]] for s in ("train", "validation")]
        dev = {"v5_raw": score(labels[valid], logits[valid, :classes].argmax(1))}
        for name, x in (("v5_linear", vectors), ("emotion2vec_linear", teacher)):
            pred, cfg = probe(x, labels, train, valid, valid)
            dev[name] = score(labels[valid], pred) | cfg
        print(corpus, dev, flush=True)
        result["development"][corpus] = dev
        if corpus == "ravdess":
            result["paper_style_utterance_linear"] = evaluate_folds([rows[i] for i in indices], teacher[indices])
            print(result["paper_style_utterance_linear"]["mean"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "reference.json")
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(reference(), indent=2, allow_nan=False) + "\n")
