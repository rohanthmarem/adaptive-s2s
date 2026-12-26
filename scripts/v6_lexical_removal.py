import hashlib
import json
from pathlib import Path

import numpy as np

PROTOCOL = Path("experiments/encoder_v6/lexical_removal_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())
SLOTS = ("first", "mean", "last")


def operator(examples, labels, strength):
    if (examples.ndim != 3 or labels.shape != (len(examples),) or not len(examples)
            or not np.isfinite(examples).all() or not 0 <= strength <= 1):
        raise ValueError("Expected finite word observations and a strength between zero and one")
    x = examples.astype(np.float64)
    center = x.mean((0, 1))
    n, slices, depth = x.shape
    x -= x.mean(axis=0)
    flat = x.reshape(n * slices, depth)
    covariance = flat.T @ flat / len(flat)
    epsilon = SPEC["regularization"] * np.trace(covariance) / depth
    covariance.flat[::depth + 1] += max(epsilon, 1e-10)
    values, vectors = np.linalg.eigh(covariance)
    sqrt = np.sqrt(values)
    whiten = (vectors / sqrt) @ vectors.T
    unwhiten = (vectors * sqrt) @ vectors.T
    concept = np.concatenate([x[labels == k].mean(0) for k in np.unique(labels)], axis=0)
    directions = whiten @ concept.T
    u, s, _ = np.linalg.svd(directions, full_matrices=False)
    rank = int((s > max(1e-10, s[0] * 1e-8)).sum())
    basis = u[:, :rank]
    removed = strength * (unwhiten @ basis) @ (basis.T @ whiten)
    return np.eye(depth) - removed, removed @ center, rank


def compose(weight, bias, projection, offset):
    return (weight @ projection).astype(np.float32), (bias + weight @ offset).astype(np.float32)


def ablate(weight, bias, words, labels, spans):
    from v6_lexical import features

    data = features(words, spans).reshape(len(labels), len(SLOTS), -1)
    for name, strength in SPEC["conditions"].items():
        if strength == 0:
            yield name, weight, bias, 0
        else:
            slots = [SLOTS.index(s) for s in SPEC["features"][name]]
            projection, offset, rank = operator(data[:, slots], labels, strength)
            yield name, *compose(weight, bias, projection, offset), rank


def ranking(report):
    if report["split"] != "validation" or report["removal"] != hashlib.sha256(PROTOCOL.read_bytes()).hexdigest():
        raise ValueError("The comparison must use the declared development protocol")
    gate = SPEC["gate"]
    systems = [k.rsplit("_", 1)[0] for k in SPEC["models"]]
    conditions = {}
    eligible = {}
    for label in SPEC["features"]:
        runs = {}
        for name in systems:
            base = name + "_base_tone"
            candidate = name + "_" + label + "_tone"
            lex = report["lexical"]
            reduction = 1 - lex[candidate]["macro"] / lex[base]["macro"]
            losses = {}
            for task in ("recognition", "assignment"):
                scores = [report[c][task]["models"] for c in ("cremad", "ravdess")]
                losses[task] = max(100 * (s[base]["accuracy"] - s[candidate]["accuracy"]) for s in scores)
            passed = (reduction >= gate["minimum_relative_reduction_in_word_recall"]
                      and losses["assignment"] <= gate["maximum_loss_pp_per_corpus_same_words"]
                      and losses["recognition"] <= gate["maximum_loss_pp_per_corpus_recognition"])
            runs[name] = {"relative_reduction": reduction, "worst_loss_pp": losses, "passes": passed}
        conditions[label] = runs
        if all(run["passes"] for run in runs.values()):
            eligible[label] = min(run["relative_reduction"] for run in runs.values())
    return {"eligible": sorted(eligible, key=eligible.get, reverse=True), "conditions": conditions}


if __name__ == "__main__":
    print(json.dumps(ranking(json.loads(PROTOCOL.with_name("erasure117.json").read_text())), indent=2))
