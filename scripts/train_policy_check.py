from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from policy_ami import templates
from policy_check_data import DEST, read_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from train_policy_planner import FPR_BUDGET, fit, operating_point, scores_at

from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_check import CheckPlanner, ContourScore, check_words
from inkling_duplex.policy_planner import LinearScore, planner_guard

ARTIFACT = Path("experiments/policy/check.json")
REFERENCE = ("rise", 1.5, 10)
TRIALS = (REFERENCE, ("motion", 1.5, 10), ("full", 4.0, 40), ("full", 1.5, 10), ("full", 1.5, 40))


def columns(features, kind):
    if kind == "rise":
        return ["rise"]
    if kind == "motion":
        return sorted(k for k in features if k.startswith(("rank", "weighted", "stable")))
    if kind == "full":
        return sorted(features)
    raise ValueError(f"Unknown voice features {kind}")


def fit_voice(samples, target, trial):
    kind, clip, penalty = trial
    names = columns(samples[0], kind)
    x = np.asarray([[item[k] for k in names] for item in samples])
    means, scales = x.mean(axis=0), x.std(axis=0)
    scales[scales == 0] = 1
    z = np.clip((x - means) / scales, -clip, clip)
    model = LogisticRegression(tol=1e-7, max_iter=500)
    model.fit(z, target, sample_weight=np.full(len(target), 1.0 / penalty))
    prior = math.log(target.mean() / (1 - target.mean()))

    def keyed(values):
        return dict(zip(names, values.round(9).tolist(), strict=True))

    linear = LinearScore(round(float(model.intercept_[0]) - prior, 9), keyed(model.coef_[0]))
    return ContourScore(linear, keyed(means), keyed(scales), clip)


def train(rows):
    if not rows or any(row["split"] != "train" for row in rows):
        raise ValueError("Fit only the SBC training partition")
    active = np.array([planner_guard(ReplyTurn.parse(r["text"]), ()) is None for r in rows])
    y = np.asarray([r["target"] for r in rows])
    words = [check_words(r["text"]) for r in rows]
    audio = [r["voice"] for r in rows]
    usable = np.array([bool(x) for x in audio])
    novel = np.zeros(len(rows), dtype=bool)
    text = {p: np.full(len(rows), np.nan) for p in (2, 5, 10)}
    voice = {trial: np.full(len(rows), np.nan) for trial in TRIALS}
    groups = [row["team"] for row in rows]
    folds = []
    for tr, va in GroupKFold(n_splits=5).split(rows, groups=groups):
        folds.append(sorted({groups[i] for i in va}))
        seen = set().union(*(templates(rows[i]["text"]) for i in tr))
        novel[va] = [seen.isdisjoint(templates(rows[i]["text"])) for i in va]
        for penalty, predictions in text.items():
            scorer = fit([words[i] for i in tr], y[tr], penalty)
            predictions[va] = [scorer(words[i]) for i in va]
        good = tr[usable[tr]]
        for trial, predictions in voice.items():
            scorer = fit_voice([audio[i] for i in good], y[good], trial)
            predictions[va] = [scorer(audio[i]) for i in va]
    if not all(np.isfinite(z).all() for z in (*text.values(), *voice.values())):
        raise ValueError("Incomplete out-of-fold predictions")

    def ap(z, mask=active):
        return float(average_precision_score(y[mask], z[mask]))

    lexical = {p: ap(z) for p, z in text.items()}
    penalty = max(lexical, key=lexical.get)
    base = text[penalty]
    candidates = [
        (trial, weight, base + weight * z)
        for trial, z in voice.items()
        for weight in (0.5, 0.75, 1.0, 1.25, 1.5)
    ]
    choice, strength, fused = max(candidates, key=lambda candidate: ap(candidate[2]))
    cutoffs = {k: operating_point(y[active], z[active]) for k, z in {"text": base, "fused": fused}.items()}
    threshold = max(cutoffs.values())
    planner = CheckPlanner(
        fit(words, y, penalty),
        fit_voice([row for row in audio if row], y[usable], choice),
        threshold,
        strength,
    )
    held = active & novel
    summary = {
        "train_n": len(rows),
        "train_eligible_n": int(active.sum()),
        "train_eligible_positive": int(y[active].sum()),
        "train_voice_n": int(usable.sum()),
        "novel_eligible_n": int(held.sum()),
        "novel_eligible_positive": int(y[held].sum()),
        "held_groups": folds,
        "text_ap_by_penalty": lexical,
        "text_penalty": penalty,
        "voice_trial": list(choice),
        "voice_weight": strength,
        "oof_trials": [
            {
                "parameters": [*trial, weight],
                "ap": ap(z),
                "novel_ap": ap(z, held),
            }
            for trial, weight, z in candidates
        ],
        "fpr_budget": FPR_BUDGET,
        "budget_cutoffs": cutoffs,
        "common_threshold_oof": {
            key: scores_at(y[active], z[active], threshold) | {"novel_ap": ap(z, held)}
            for key, z in {"text": base, "fused": fused}.items()
        },
    }
    return planner, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--out", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    rows, inputs = read_split(args.data, "train")
    with threadpool_limits(limits=1):
        model, selection = train(rows)
    selection["train_sha256"] = inputs["sha256"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(
        json.dumps(asdict(model) | {"selection": selection}, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )
    if CheckPlanner.from_file(temp) != model:
        raise ValueError("Weights changed during export")
    temp.replace(args.out)
    print(len(model.text.weights), len(model.voice.model.weights), selection["voice_trial"], model.strength)
    print(json.dumps(selection["common_threshold_oof"], indent=2))


if __name__ == "__main__":
    main()
