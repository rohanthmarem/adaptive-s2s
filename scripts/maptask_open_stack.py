from __future__ import annotations

import argparse
import json
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from scripts.maptask_download import WORK, checksum, read_checked, save
from scripts.maptask_eval import match
from scripts.maptask_open import FOLDS, OPEN, partition
from scripts.maptask_open_calibration import (
    held_predictions,
    labels_and_groups,
    upper_cut,
)
from scripts.maptask_open_diagnostics import LOCK, LOCK_SHA
from scripts.maptask_report import DIR

PIN = "911e76ff6f7e00d8f5b65cff07b817adf13deb449de9d41f16b598c152362ac5"
SPEC = json.loads(read_checked(DIR / "maptask_open_stack_protocol.json", PIN))
if SPEC["base_lock"] != LOCK_SHA:
    raise ValueError("Mismatched input lock")
CONFIG = SPEC["selection"]
INPUTS = tuple(SPEC["inputs"])
STACK = OPEN / "stack"


def train_pairs(rows):
    compact = []
    by_id = {}
    with (WORK / "train" / "metadata.jsonl").open("rb") as f:
        for i, (r, m) in enumerate(zip(rows, f, strict=True)):
            meta = json.loads(m)
            if r.id != meta["id"]:
                raise ValueError("Wrong row order")
            if r.label is not None:
                compact.append(
                    {
                        "id": r.id,
                        "text": r.text,
                        "role": r.role,
                        "frames": r.frames,
                        "speaker": meta["speaker"],
                        "target": r.label,
                    }
                )
                by_id[r.id] = i
    paired = match(compact)
    return np.array([(by_id[a], by_id[b]) for a, b in paired], dtype=np.int64).T


def expand(rows, raw, metadata):
    x = np.column_stack(raw)
    if not metadata:
        return x
    words = np.array([len(r.text.split()) for r in rows])
    duration = np.log(np.array([r.frames for r in rows]) / 20000)
    single = (words == 1).astype(float)
    role = np.array([r.role == "g" for r in rows], dtype=float)
    return np.column_stack(
        (
            x,
            duration,
            duration**2,
            np.log(words),
            single,
            role,
            duration - np.log(words),
            *(x * col[:, None] for col in (duration, single, role)),
        )
    )


def features(source, rows, dev, folds):
    train_ids = [r.id for r in rows]
    dev_ids = [r.id for r in dev]
    a = []
    b = []
    manifest = {"fits": {}, "iteration_limit": [], "features": LOCK["features"]}
    for kind in INPUTS[: INPUTS.index(source) + 1]:
        heads = ("scope", "choice", "request", "acknowledge") if kind == "alpha157" else ("scope", "choice")
        for head in heads:
            trainv, devv = held_predictions(kind, head, train_ids, dev_ids, folds, manifest)
            a.append(trainv)
            b.append(devv)
    if any(LOCK["fits"][k] != v for k, v in manifest["fits"].items()):
        raise ValueError("Changed base logits")
    return expand(rows, a, source != "text"), expand(dev, b, source != "text")


def probs(linear):
    logits = np.column_stack((linear, np.zeros(len(linear))))
    logits -= logits.max(axis=1, keepdims=True)
    mass = np.exp(logits)
    return mass / mass.sum(axis=1, keepdims=True)


def loss(coef, x, y, outputs, ridge):
    w = coef.reshape(x.shape[1], outputs)
    p = probs(x @ w)
    label_idx = np.arange(len(y)), y
    objective = -np.log(p[label_idx]).sum() + 0.5 * ridge * np.sum(w[1:] ** 2)
    p[label_idx] -= 1
    grad = x.T @ p[:, :outputs]
    grad[1:] += ridge * w[1:]
    return objective, grad.ravel()


def fit(x, y, outputs):
    opts = SPEC["estimator"]
    if set(y) != set(range(outputs + 1)):
        raise ValueError("Invalid training classes")
    result = minimize(
        loss,
        np.zeros(x.shape[1] * outputs),
        args=(x, y, outputs, opts["ridge"]),
        jac=True,
        method=opts["optimizer"],
        options={"ftol": opts["ftol"], "maxiter": opts["maxiter"]},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Calibration optimization failed")
    return result.x.reshape(x.shape[1], outputs)


def apply(raw, state):
    z = (raw - state["center"]) / state["scale"]
    x = np.column_stack((np.ones(len(raw)), np.clip(z, -6, 6)))
    p = probs(x @ state["class"])
    membership = np.column_stack([probs(x @ state[k])[:, 0] for k in ("ack", "request")])
    return p, membership


def estimate(raw, labels, paired):
    scale = raw.std(axis=0)
    scale[scale < 1e-7] = 1
    state = {"center": raw.mean(axis=0), "scale": scale}
    x = np.column_stack((np.ones(len(raw)), np.clip((raw - state["center"]) / scale, -6, 6)))
    state["class"] = fit(x, labels, 2)
    for c, name in enumerate(("ack", "request")):
        use = labels == c
        state[name] = fit(x[use], (~paired[use]).astype(int), 1)
    return state


def crossfit(x, labels, folds, pairs):
    paired = np.zeros(len(x), dtype=bool)
    paired[pairs.ravel()] = True
    if not np.array_equal(folds[pairs[0]], folds[pairs[1]]):
        raise ValueError("A training pair straddled a held fold")
    probs_oof = np.full((len(x), 3), np.nan)
    membership_oof = np.full((len(x), 2), np.nan)
    for fold in FOLDS:
        mask = folds == fold
        state = estimate(x[~mask], labels[~mask], paired[~mask])
        probs_oof[mask], membership_oof[mask] = apply(x[mask], state)
    if not np.isfinite(probs_oof).all() or not np.isfinite(membership_oof).all():
        raise ValueError("Incomplete meta-calibration rows")
    return probs_oof, membership_oof, estimate(x, labels, paired)


def odds(prob, membership, label, cost, multiplier):
    value = prob[:, label] / np.maximum(1e-15, prob[:, 2] + cost * prob[:, 1 - label])
    if multiplier:
        value = value * (1 + multiplier * membership[:, label])
    return value


def choose(prob, membership, labels, pairs, instruction, budget, explore):
    r = labels == 1
    a = labels == 0
    other = labels == 2
    true_r, true_a = pairs
    weights = CONFIG["utility_weights"]
    best = None
    options = SPEC["exploratory"]["multipliers"] if explore else [0]
    for coefficient in options:
        ack_options = []
        for cost in CONFIG["relative_cost"]:
            score = odds(prob, membership, 0, cost, coefficient)
            cut = max(
                upper_cut(score[other], CONFIG["max_other_to_ack"]),
                upper_cut(score[r], CONFIG["max_request_to_ack"]),
            )
            ack_options.append((cost, cut, score > cut))
        for cost in CONFIG["relative_cost"]:
            score = odds(prob, membership, 1, cost, coefficient)
            cut = max(upper_cut(score[m], budget) for m in (other, ~r, instruction))
            issue = score > cut
            recall = np.sum(issue & r) / r.sum()
            for ack_cost, ack_cut, accept in ack_options:
                ack = accept & ~issue
                ack_recall = np.sum(a & ack) / a.sum()
                both = np.mean(issue[true_r] & ack[true_a])
                utility = (
                    weights["both_right"] * both
                    + weights["request_recall"] * recall
                    + weights["ack_recall"] * ack_recall
                )
                key = (
                    recall >= CONFIG["minimum_training_request_recall_if_feasible"],
                    utility,
                    recall,
                    ack_recall,
                )
                if best is None or key > best:
                    best = key
                    result = {
                        "membership": coefficient,
                        "cost_request": cost,
                        "cost_ack": ack_cost,
                        "cut_request": cut,
                        "cut_ack": ack_cut,
                        "oof_utility": float(utility),
                        "oof_recall": float(recall),
                        "oof_ack_recall": float(ack_recall),
                        "oof_both_rate": float(both),
                    }
    return result


def act(prob, membership, rule):
    request = odds(prob, membership, 1, rule["cost_request"], rule["membership"])
    ack = odds(prob, membership, 0, rule["cost_ack"], rule["membership"])
    return np.where(request > rule["cut_request"], 1, np.where(ack > rule["cut_ack"], 0, -1))


def run(source):
    start = perf_counter()
    rows, _ = partition("train")
    dev, _ = partition("dev")
    tags, instruction, folds = labels_and_groups(rows)
    labels = np.where(tags == -1, 2, tags)
    pairs = train_pairs(rows)
    x, z = features(source, rows, dev, folds)
    prob, membership, state = crossfit(x, labels, folds, pairs)
    rules = {}
    for budget in CONFIG["request_budgets"]:
        for explore, name in ((False, "plain"), (True, "exploratory")):
            rules[name + "/" + str(budget)] = choose(
                prob, membership, labels, pairs, instruction, budget, explore
            )
    pred, member = apply(z, state)
    payload = {
        "input": source,
        "protocol": PIN,
        "base_lock": LOCK_SHA,
        "rules": rules,
        "weights": {k: v.tolist() for k, v in state.items()},
        "ids": [r.id for r in dev],
        "posterior": pred.tolist(),
        "membership": member.tolist(),
        "actions": {k: act(pred, member, rule).tolist() for k, rule in rules.items()},
    }
    path = STACK / (source + ".json")
    save(path, json.dumps(payload, sort_keys=True, allow_nan=False).encode())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    return {
        "input": source,
        "sha256": checksum(path),
        "peak_mib": round(peak, 2),
        "elapsed": round(perf_counter() - start, 4),
        "features": x.shape[1],
        "primary": rules["plain/" + str(SPEC["primary"]["budget"])],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", choices=INPUTS, required=True)
    args = p.parse_args()
    print(json.dumps(run(args.input), sort_keys=True))
