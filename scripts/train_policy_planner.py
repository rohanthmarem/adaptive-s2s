from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from policy_ami import DEST, block_templates, disjoint, read_rows
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_planner import (
    LinearScore,
    ReplyPlanner,
    text_features,
    voice_features,
)

ARTIFACT = Path("experiments/policy/planner.json")
FPR_BUDGET = 0.025
BLOCKED = -1e6


def fit(features, y, penalty, *, center=False):
    counts = Counter(k for sample in features for k in sample)
    vectorizer = DictVectorizer()
    x = vectorizer.fit_transform([{k: v for k, v in sample.items() if counts[k] >= 4} for sample in features])
    model = LogisticRegression(tol=1e-7, max_iter=600)
    model.fit(x, y, sample_weight=np.full(len(y), 1.0 / penalty))
    bias = float(model.intercept_[0])
    if center:
        bias -= float(np.mean(model.decision_function(x)))
    weights = dict(zip(vectorizer.get_feature_names_out(), model.coef_[0].round(8).tolist(), strict=True))
    return LinearScore(round(bias, 8), weights)


def folds(rows):
    groups = [r["team"] for r in rows]
    index = {r["key"]: i for i, r in enumerate(rows)}
    for tr, val in GroupKFold(n_splits=5).split(rows, groups=groups):
        train = [rows[i] for i in tr]
        held = [rows[i] for i in val]
        disjoint(train, held)
        blocked = block_templates(train, held)
        yield tr, np.array([index[r["key"]] for r in blocked], dtype=int)


def fit_voice(voices, y, indices):
    good = [i for i in indices if voices[i]]
    return fit([voices[i] for i in good], y[good], 5, center=True)


def operating_point(y, scores, budget=FPR_BUDGET):
    negatives = np.sort(scores[y == 0])[::-1]
    boundary = negatives[int(len(negatives) * budget)]
    return float(np.nextafter(boundary, np.inf))


def scores_at(y, z, threshold):
    positive = z >= threshold
    return {
        "average_precision": float(average_precision_score(y, z)),
        "true_hints": int(np.sum(positive & (y == 1))),
        "false_hints": int(np.sum(positive & (y == 0))),
    }


def train(rows):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Only AMI train observations may be fit")
    y = np.array([r["target"] for r in rows])
    texts = [text_features(r["text"]) for r in rows]
    voices = [voice_features(r["text"], r["cue"]) for r in rows]
    protected = np.array([ReplyTurn.parse(r["text"]).protected(()) is not None for r in rows])
    split = list(folds(rows))
    held = np.concatenate([v for _, v in split])
    words = {penalty: np.full(len(rows), np.nan) for penalty in (2, 5, 10)}
    changes = np.zeros(len(rows))
    for tr, va in split:
        for penalty, z in words.items():
            fitted = fit([texts[i] for i in tr], y[tr], penalty)
            z[va] = [fitted(texts[i]) for i in va]
            z[va[protected[va]]] = BLOCKED
        voice = fit_voice(voices, y, tr)
        changes[va] = [voice(voices[i]) if voices[i] and not protected[i] else 0.0 for i in va]

    target = y[held]
    lexical = {p: float(average_precision_score(target, z[held])) for p, z in words.items()}
    penalty = max(lexical, key=lexical.get)
    text = words[penalty][held]
    fusion = {s: text + s * changes[held] for s in (0.0, 0.25, 0.5, 1.0)}
    strength = max(fusion, key=lambda s: average_precision_score(target, fusion[s]))
    threshold = max(operating_point(target, z) for z in (text, fusion[strength]))
    model = ReplyPlanner(fit(texts, y, penalty), fit_voice(voices, y, range(len(rows))), threshold, strength)
    selection = {
        "train_n": len(rows),
        "train_teams": len({r["team"] for r in rows}),
        "train_speakers": len({r["speaker"] for r in rows}),
        "train_good_audio": sum(bool(v) for v in voices),
        "held_per_fold": [len(v) for _, v in split],
        "held_n": len(held),
        "held_positive": int(target.sum()),
        "held_protected": int(protected[held].sum()),
        "held_good_audio": sum(bool(voices[i]) for i in held),
        "text_ap_by_l2_penalty": lexical,
        "penalty": penalty,
        "fpr_budget": FPR_BUDGET,
        "audio_strength": strength,
        "sweep_at_common_threshold": {s: scores_at(target, z, threshold) for s, z in fusion.items()},
    }
    return model, selection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--out", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    rows = read_rows(args.data, "train")
    with threadpool_limits(limits=1):
        planner, selection = train(rows)
    selection["train_sha256"] = hashlib.sha256((args.data / "ami_train.jsonl").read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(asdict(planner) | {"selection": selection}, allow_nan=False, sort_keys=True, indent=2)
        + "\n"
    )
    if ReplyPlanner.from_file(tmp) != planner:
        raise ValueError("Planner serialization changed weights")
    tmp.replace(args.out)
    print(json.dumps(selection, indent=2))
    print(len(planner.text.weights), len(planner.voice.weights), planner.threshold)


if __name__ == "__main__":
    main()
