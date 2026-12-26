import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from v6_data import WORK, aligned, digest


def training_posteriors(rows, teacher):
    if any(r["split"] == "test" for r in rows):
        raise ValueError("Test clips cannot be used in distillation")
    target = np.zeros((len(rows), 8), np.float32)
    labels = np.array([r["label_idx"] for r in rows])
    fold = np.array([r["fold"] for r in rows])
    speakers = np.array([r["speaker"] for r in rows])
    if np.any((fold == 4) != np.array([r["split"] == "validation" for r in rows])):
        raise ValueError("Invalid calibration split")
    for name in ("cremad", "ravdess"):
        keep = np.array([r["corpus"] == name for r in rows])
        for k in range(4):
            train, held = np.flatnonzero(keep & (fold < 4) & (fold != k)), np.flatnonzero(keep & (fold == k))
            if set(speakers[held]) & set(speakers[train]):
                raise ValueError("Teacher must leave each target speaker out")
            scaler = StandardScaler().fit(teacher[train])
            reg = {"alpha": 100.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.01}
            probe = LogisticRegression(max_iter=1600, tol=1e-5, **reg)
            probe.fit(scaler.transform(teacher[train]), labels[train])
            target[np.ix_(held, probe.classes_)] = probe.predict_proba(scaler.transform(teacher[held]))
        selected = keep & (fold < 4)
        print(name, selected.sum(), float((target[selected].argmax(1) == labels[selected]).mean()), flush=True)
    if not np.allclose(target.sum(1), fold < 4):
        raise ValueError("Every training row must have an out-of-fold teacher")
    return target


def build(path, out):
    clips, _, teacher = aligned()
    ids = [i for i, r in enumerate(clips) if r["split"] != "test"]
    rows = [clips[i] for i in ids]
    with np.load(path) as prior:
        if not np.array_equal(prior["ids"], [r["id"] for r in rows]):
            raise ValueError("Wrong order in training package")
        targets = training_posteriors(rows, teacher[ids])
        np.savez_compressed(out, **prior, posterior=targets.astype(np.float16))
    print(json.dumps({"base": digest(path), "new": digest(out), "size": out.stat().st_size}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=WORK / "development.npz")
    parser.add_argument("--out", type=Path, default=WORK / "posteriors.npz")
    options = parser.parse_args()
    build(options.data, options.out)
