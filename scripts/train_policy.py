from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits

from inkling_duplex.policy_acoustics import (
    FEATURES,
    TONE_ACTION,
    acoustic_features,
    choose_delivery,
)

ACTIONS = sorted(set(TONE_ACTION.values()))
PLAIN = ACTIONS.index("plain")
WARM = ACTIONS.index("warm")
NEGATIVE = (ACTIONS.index("support"), ACTIONS.index("validate"))


def read_cues(path, *, training):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate examples in {path}")
    for row in rows:
        if training:
            if row["fold"] < 0 or row["source"] != f"oof_fold{row['fold']}":
                raise ValueError("Calibration requires out-of-fold predictions")
        elif row["fold"] != -1 or row["source"] != "main_unseen_test":
            raise ValueError("Evaluation requires held-out predictions")
    return rows


def features(row):
    values = acoustic_features(row["affect_probs"], row["valence"], row["arousal"])
    if values is None:
        raise ValueError(f"Invalid acoustic inputs for {row['id']}")
    return values


def encode(labels):
    return np.array([ACTIONS.index(label) for label in labels])


def target(rows, key="modal_human_label"):
    return encode([TONE_ACTION[row[key]] for row in rows])


def raw_decision(rows):
    return encode(
        [TONE_ACTION.get(row["pred_tone"], "plain") if row["evidence"] == "good" else "plain" for row in rows]
    )


def matched_coverage(rows, raw, decision):
    chosen = int(np.sum(decision != PLAIN))
    confidence = np.array(
        [
            row["affect_probs"].get(row["pred_tone"], 0.0) if hint != PLAIN else -1.0
            for row, hint in zip(rows, raw, strict=True)
        ]
    )
    keep = np.argsort(-confidence, kind="stable")[:chosen]
    out = np.full_like(raw, PLAIN)
    out[keep] = raw[keep]
    return out


def measures(y, pred):
    k = len(ACTIONS)
    confusion = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    hits = np.diag(confusion)
    total = confusion.sum(axis=1)
    chosen = confusion.sum(axis=0)
    selected = len(y) - chosen[PLAIN]
    active = total > 0
    return {
        "accuracy": float(hits.sum() / len(y)),
        "balanced_accuracy": float(np.mean(hits[active] / total[active])),
        "macro_f1": float(np.mean(2 * hits[active] / (total + chosen)[active])),
        "hint_rate": float(selected / len(y)),
        "hint_precision": float((hits.sum() - hits[PLAIN]) / max(1, selected)),
        "false_hint_on_plain": float((total[PLAIN] - hits[PLAIN]) / max(1, total[PLAIN])),
        "warm_on_negative_per_turn": float(confusion[list(NEGATIVE), WARM].sum() / len(y)),
    }


def fit(x, y, exponent):
    counts = np.bincount(y, minlength=len(ACTIONS))
    if not counts.all():
        raise ValueError("Every action needs training examples")
    weights = (len(y) / (len(ACTIONS) * counts[y])) ** exponent
    return LogisticRegression(max_iter=1000, tol=1e-6).fit(x, y, sample_weight=weights)


def tune(rows):
    owners = {}
    for row in rows:
        if owners.setdefault(row["speaker"], row["fold"]) != row["fold"]:
            raise ValueError("Speaker crosses calibration folds")
    rows = [r for r in rows if r["evidence"] == "good" and r["modal_human_prob"] >= 0.5]
    x, y = np.array([features(r) for r in rows]), target(rows)
    groups = np.array([r["fold"] for r in rows])
    baseline = measures(y, raw_decision(rows))
    candidates = []
    for exponent in (0.0, 0.25, 0.5, 0.75, 1.0):
        probabilities = np.zeros((len(y), len(ACTIONS)))
        for tr, val in LeaveOneGroupOut().split(x, y, groups):
            probabilities[val] = fit(x[tr], y[tr], exponent).predict_proba(x[val])
        for threshold in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
            pred = np.where(probabilities.max(1) >= threshold, probabilities.argmax(1), PLAIN)
            metrics = measures(y, pred)
            if (
                metrics["accuracy"] >= baseline["accuracy"]
                and metrics["false_hint_on_plain"] <= 0.8 * baseline["false_hint_on_plain"]
                and metrics["hint_rate"] >= 0.9 * baseline["hint_rate"]
                and metrics["warm_on_negative_per_turn"] <= baseline["warm_on_negative_per_turn"]
            ):
                candidates.append(dict(exponent=exponent, threshold=threshold, **metrics))
    if not candidates:
        raise ValueError("No candidate met the development error and coverage constraints")
    best = max(candidates, key=lambda c: c["macro_f1"])
    model = fit(x, y, best["exponent"])
    weights = {
        name: tuple(round(float(w), 8) for w in (bias, *coef))
        for name, bias, coef in zip(ACTIONS, model.intercept_, model.coef_, strict=True)
    }
    return weights, {
        "n": len(rows),
        "speakers": len(owners),
        "features": list(FEATURES),
        "raw": baseline,
        "selected": best,
        "eligible": len(candidates),
        "tried": 35,
    }


def clustered_delta(difference, groups, draws=5000, *, cluster="speaker"):
    if not len(difference) or len(difference) != len(groups):
        raise ValueError("Clustered estimates require one group per difference")
    _, idx = np.unique(groups, return_inverse=True)
    sums = np.bincount(idx, weights=difference)
    counts = np.bincount(idx)
    sampled = np.random.default_rng(42).integers(len(sums), size=(draws, len(sums)))
    boot = sums[sampled].sum(1) / counts[sampled].sum(1)
    return {
        "estimate": float(np.mean(difference)),
        f"{cluster}_ci95": [float(v) for v in np.quantile(boot, (0.025, 0.975))],
    }


def within_speaker_shuffle(rows, y, pred):
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["speaker"], r["sentence_code"]].append(i)
    hits = np.full(len(rows), np.nan)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        matrix = y[idx, None] == pred[idx]
        hits[idx] = (matrix.sum(1) - matrix.diagonal()) / (len(idx) - 1)
    return hits


def assess(rows, weights, threshold, *, key="modal_human_label", fitted=None):
    y, raw = target(rows, key), raw_decision(rows)
    decision = encode(
        [
            choose_delivery(features(r), weights, threshold) if r["evidence"] == "good" else "plain"
            for r in rows
        ]
    )
    speakers = np.array([r["speaker"] for r in rows])
    plain = y == PLAIN
    hits = (decision == y).astype(float)
    shuffled = within_speaker_shuffle(rows, y, decision)
    valid = np.isfinite(shuffled)
    filtered = matched_coverage(rows, raw, decision)
    result = {
        "n": len(y),
        "speakers": len(set(speakers)),
        "unreliable": sum(r["evidence"] != "good" for r in rows),
        "target_counts": dict(collections.Counter(ACTIONS[label] for label in y)),
        "raw": measures(y, raw),
        "policy": measures(y, decision),
        "missing": measures(y, np.full_like(y, PLAIN)),
        "raw_delta": clustered_delta(hits - (raw == y), speakers),
        "false_hint_delta": clustered_delta(
            (decision[plain] != PLAIN).astype(float) - (raw[plain] != PLAIN), speakers[plain]
        ),
        "false_hint_counts": {
            "raw": int(np.sum(raw[plain] != PLAIN)),
            "policy": int(np.sum(decision[plain] != PLAIN)),
            "plain": int(np.sum(plain)),
        },
        "swapped": {
            "n": int(valid.sum()),
            "accuracy": float(shuffled[valid].mean()),
            "matched_accuracy": float(hits[valid].mean()),
            "matched_delta": clustered_delta(hits[valid] - shuffled[valid], speakers[valid]),
        },
    }
    if np.sum(filtered != PLAIN) == np.sum(decision != PLAIN):
        result["raw_top_confidence_at_policy_coverage"] = measures(y, filtered)
        result["matched_coverage_delta"] = clustered_delta(hits - (filtered == y), speakers)
    if fitted:
        other = raw_decision([fitted[r["id"]] for r in rows])
        result["fitted_v5"] = measures(y, other)
        result["fitted_delta"] = clustered_delta(hits - (other == y), speakers)
    return result


def evaluate(rows, weights, threshold, fitted):
    crema = [r for r in rows if r["corpus"] == "cremad"]
    rav = [r for r in rows if r["corpus"] == "ravdess"]
    majority = [r for r in crema if r["modal_human_prob"] >= 0.50]
    strict = [r for r in majority if r["modal_human_prob"] > 0.50]
    agreed = [r for r in majority if r["modal_human_label"] == r["label"]]
    splits = {
        "majority_plus_ravdess": (majority + rav, "modal_human_label"),
        "cremad_majority": (majority, "modal_human_label"),
        "cremad_strict_majority": (strict, "modal_human_label"),
        "cremad_acted_agreed": (agreed, "label"),
        "cremad_acted_all": (crema, "label"),
        "ravdess_acted": (rav, "label"),
    }
    return {
        name: assess(part, weights, threshold, key=key, fitted=fitted) for name, (part, key) in splits.items()
    }


def export(weights, threshold):
    rows = [f"MIN_SCORE = {threshold}", "ACTION_WEIGHTS = {"]
    for name, coefficients in weights.items():
        rows.append(f'    "{name}": (')
        rows.extend(f"        {number}," for number in coefficients)
        rows.append("    ),")
    return "\n".join([*rows, "}", ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("out/causal_prosody_v4"))
    parser.add_argument("--fitted", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/policy"))
    args = parser.parse_args()
    train, test = args.data / "oof_train_cues.jsonl", args.data / "test_cues.jsonl"
    development = read_cues(train, training=True)
    with threadpool_limits(limits=1):
        weights, tuning = tune(development)
    threshold = tuning["selected"]["threshold"]
    heldout = read_cues(test, training=False)
    if {r["speaker"] for r in development} & {r["speaker"] for r in heldout}:
        raise ValueError("Test speakers overlap calibration")
    fitted = None
    if args.fitted:
        fitted = {r["id"]: r for r in json.loads(args.fitted.read_text())}
        if set(fitted) != {r["id"] for r in heldout}:
            raise ValueError("Mismatched fitted baseline IDs")
    report = {
        "inputs_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (train, test, args.fitted)
            if path
        },
        "tuning": tuning,
        "tone_to_response_hint": TONE_ACTION,
        "test": evaluate(heldout, weights, threshold, fitted),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "policy_weights.py").write_text(export(weights, threshold))
    (args.out / "calibration.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print("OOF", tuning)
    for name, data in report["test"].items():
        print(name, data["n"], data["raw_delta"], data["false_hint_delta"])


if __name__ == "__main__":
    main()
