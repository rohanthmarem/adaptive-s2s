from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from benchmark_policy_check import eligible
from policy_check_data import DEST, digest, read_split
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits
from train_policy_check import ARTIFACT, fit_voice
from train_policy_planner import fit, scores_at

from inkling_duplex.policy_check import CheckPlanner, check_words

CALIBRATION = Path("experiments/policy/check_calibration.json")
EXPORT = DEST / "robust.json"


def crossfit(rows, selection):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Calibration requires only train speakers")
    y = np.array([r["target"] for r in rows])
    words = [check_words(r["text"]) for r in rows]
    z = np.full((len(rows), 2), np.nan)
    for held in selection["held_groups"]:
        held_out = np.array([r["team"] in held for r in rows])
        train, test = np.flatnonzero(~held_out), np.flatnonzero(held_out)
        if not len(test) or np.isfinite(z[test]).any():
            raise ValueError("Invalid held-out speaker groups")
        usable = [i for i in train if rows[i]["voice"]]
        lexical = fit([words[i] for i in train], y[train], selection["text_penalty"])
        voice = fit_voice([rows[i]["voice"] for i in usable], y[usable], selection["voice_trial"])
        for i in test:
            z[i] = lexical(words[i]), voice(rows[i]["voice"])
    if not np.isfinite(z).all():
        raise ValueError("Missing out-of-fold scores")
    return y, z[:, 0], z[:, 1]


def matched_swaps(rows):
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        if row["voice"] and eligible(row):
            buckets[row["speaker"], len(row["text"].split())].append(i)
    active = []
    recipients, donors, weights = [], [], []
    for group in buckets.values():
        size = len(group)
        if size < 2:
            continue
        active.extend(group)
        i, j = np.where(~np.eye(size, dtype=bool))
        recipients.append(np.asarray(group)[i])
        donors.append(np.asarray(group)[j])
        weights.append(np.full(len(i), 1 / (size - 1)))
    if not active:
        raise ValueError("No matched same-speaker permutations")
    return np.array(active), np.concatenate(recipients), np.concatenate(donors), np.concatenate(weights)


def minimize(risk, ceiling):
    trial = minimize_scalar(risk, method="bounded", bounds=(0, ceiling), options={"xatol": 1e-9})
    if not trial.success:
        raise ValueError("Calibration failed")
    return min((0.0, float(trial.x), float(ceiling)), key=risk)


def calibrate(rows, y, words, voice, ceiling):
    active, recipient, donor, weights = matched_swaps(rows)
    sign = 1 - 2 * y
    scores = sign * words
    aligned = sign * voice
    mismatched = sign[recipient] * voice[donor]
    targets = scores[recipient]

    def risk(k):
        return np.asarray(
            [
                np.logaddexp(0, scores[active] + k * aligned[active]).mean(),
                np.average(np.logaddexp(0, targets + k * mismatched), weights=weights),
            ]
        )

    best = [minimize(lambda k, i=i: risk(k)[i], ceiling) for i in range(2)]
    opt = [float(risk(k)[i]) for i, k in enumerate(best)]

    def regret(k):
        return float(np.max(risk(k) - opt))

    strength = round(minimize(regret, ceiling), 8)
    return {
        "n": len(active),
        "ordered_swaps": len(recipient),
        "conditions": ["aligned", "same_speaker_same_word_count_swap"],
        "optimal_strengths": best,
        "optimal_log_loss": opt,
        "strength": strength,
        "regret": {
            name: {"log_loss": risk(k).tolist(), "maximum_excess": regret(k)}
            for name, k in (("text", 0.0), ("original", ceiling), ("balanced", strength))
        },
    }


def train(data, artifact):
    rows, inputs = read_split(data, "train")
    source = CheckPlanner.from_file(artifact)
    selection = json.loads(artifact.read_text())["selection"]
    if inputs["sha256"] != selection["train_sha256"]:
        raise ValueError("Training set changed")
    y, words, voice = crossfit(rows, selection)
    eligible_rows = np.array([eligible(r) for r in rows])

    def statistics(k):
        return scores_at(y[eligible_rows], (words + k * voice)[eligible_rows], source.threshold)

    previous = statistics(source.strength)
    if previous["average_precision"] != selection["common_threshold_oof"]["fused"]["average_precision"]:
        raise ValueError("Reconstructed scores differ from the frozen source")
    fit_result = calibrate(rows, y, words, voice, source.strength)
    return fit_result | {
        "source_sha256": digest(artifact),
        "train_sha256": inputs["sha256"],
        "threshold": source.threshold,
        "all_eligible_oof": {
            "text": statistics(0),
            "original": previous,
            "balanced": statistics(fit_result["strength"]),
        },
    }


def export(artifact, calibration, destination):
    if destination.resolve() == artifact.resolve() or digest(artifact) != calibration["source_sha256"]:
        raise ValueError("The original model must remain unchanged")
    source = CheckPlanner.from_file(artifact)
    candidate = replace(source, strength=calibration["strength"])
    config = json.loads(artifact.read_text()) | {"strength": candidate.strength, "calibration": calibration}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(config, sort_keys=True, indent=2, allow_nan=False) + "\n")
    if CheckPlanner.from_file(temp) != candidate:
        raise ValueError("Reweighted model changed during export")
    temp.replace(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=CALIBRATION)
    parser.add_argument("--export", type=Path, default=EXPORT)
    args = parser.parse_args()
    if len({p.resolve() for p in (args.out, args.model, args.export)}) < 3:
        parser.error("Use different paths for the source, calibration and export")
    with threadpool_limits(limits=1):
        result = train(args.data, args.model)
    export(args.model, result, args.export)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    main()
