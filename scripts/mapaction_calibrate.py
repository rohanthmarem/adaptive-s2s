from __future__ import annotations

import argparse
import json
import math
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts.mapaction_data import (
    FOLDS,
    OUT,
    PIN,
    SPEC,
    code,
    divide,
    identities,
    report,
    rows,
    score_path,
)
from scripts.mapaction_design import INPUTS, branches
from scripts.mapaction_fit import provenance
from scripts.mapaction_model import supervision
from scripts.maptask_download import checksum, save

SETTINGS = SPEC["calibration"]


def scale(x, y):
    y = np.asarray(y, dtype=np.float64)
    if set(y) != {0, 1} or len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("Both classes and finite margins are required")
    params = np.array([0.0, math.log(y.mean() / (1 - y.mean()))])
    a = np.column_stack((x, np.ones(len(x))))
    if x @ (y - y.mean()) <= 0:
        return params

    def loss(v):
        t = a @ v
        return np.sum(np.logaddexp(0, t) - y * t) + 0.5 * v[0] ** 2

    for _ in range(70):
        p = expit(a @ params)
        grad = a.T @ (p - y) + [params[0], 0]
        if np.max(np.abs(grad)) < 1e-6:
            break
        hessian = (a.T * (p * (1 - p))) @ a
        hessian[0, 0] += 1
        step = np.linalg.solve(hessian, grad)
        base = loss(params)
        for _ in range(30):
            if (params - step)[0] >= 0 and loss(params - step) <= base + 1e-10:
                break
            step *= 0.5
        params -= step
    else:
        raise ValueError("Platt calibration did not converge")
    return params


def params(values, labels):
    eligible = labels[:, 0] != 2
    reply = labels[:, 2] != -1
    return np.array(
        [
            scale(values[:, 0], eligible),
            scale(values[eligible, 1], labels[eligible, 0]),
            scale(values[reply, 2], labels[reply, 2]),
        ]
    )


def transform(values, weights):
    calibrated = values * weights[:, 0] + weights[:, 1]
    scope, choice, reply = calibrated.T
    p = expit(scope)
    posterior = np.column_stack((p * expit(-choice), p * expit(choice), expit(-scope)))
    if not np.isfinite(calibrated).all() or not np.allclose(posterior.sum(1), 1):
        raise ValueError("Unusable probabilities")
    return posterior, choice, reply


def score(p, index, cost):
    return p[:, index] / np.maximum(1e-12, p[:, 2] + cost * p[:, 1 - index])


def ordered(scores, allowed):
    index = np.flatnonzero(allowed)
    order = index[np.argsort(-scores[index], kind="stable")]
    cut = np.r_[scores[order], -1.0]
    legal = np.r_[True, cut[:-1] > cut[1:]]
    return order, cut, legal


def cumulative(mask, order):
    return np.r_[0, mask[order].cumsum()]


def request_cut(scores, truth, instruction, precision):
    order, cut, legal = ordered(scores, np.full(len(truth), True))
    for mask, key in (
        (truth == 2, "max_other_request"),
        (truth != 1, "max_nonrequest_request"),
        (instruction, "max_instruct_request"),
    ):
        legal &= cumulative(mask, order) <= SETTINGS[key] * mask.sum()
    calls = np.arange(len(legal))
    positive = cumulative(truth == 1, order)
    ppv = positive / np.maximum(calls, 1)
    recall = positive / (truth == 1).sum()
    floor = legal & (recall >= SETTINGS["min_training_recall"])
    adequate = floor & (ppv >= precision)
    if adequate.any():
        last = np.flatnonzero(adequate)[-1]
    elif floor.any():
        last = np.flatnonzero(floor & (ppv == ppv[floor].max()))[-1]
    else:
        last = np.flatnonzero(legal & (recall == recall[legal].max()))[-1]
    return float(cut[last]), float(ppv[last]), float(recall[last])


def ack_cut(scores, truth, issue):
    order, cut, legal = ordered(scores, ~issue)
    for mask, key in ((truth == 2, "max_other_ack"), (truth == 1, "max_request_ack")):
        legal &= cumulative(mask, order) <= SETTINGS[key] * mask.sum()
    return float(cut[np.flatnonzero(legal)[-1]])


def actions(p, rule):
    issue = score(p, 1, rule["cost_request"]) > rule["cut_request"]
    accept = score(p, 0, rule["cost_ack"]) > rule["cut_ack"]
    return np.where(issue, 1, np.where(accept, 0, -1))


def choose(p, labels, pairs, precision, costs):
    truth = labels[:, 0]
    instruction = labels[:, 1] == SPEC["targets"]["act_order"].index("instruct")
    left, right = pairs.T
    weight = SETTINGS["utility"]
    results = []
    for request in costs:
        values = score(p, 1, request)
        threshold, ppv, recall = request_cut(values, truth, instruction, precision)
        issue = values > threshold
        for ack in costs:
            values = score(p, 0, ack)
            cutoff = ack_cut(values, truth, issue)
            accept = (values > cutoff) & ~issue
            ack_recall = float(accept[truth == 0].mean())
            strict = float((issue[left] & accept[right]).mean())
            utility = (
                weight["strict"] * strict
                + weight["request_recall"] * recall
                + weight["ack_recall"] * ack_recall
            )
            key = (
                recall >= SETTINGS["min_training_recall"],
                min(precision, ppv),
                utility,
                recall,
                ack_recall,
            )
            rule = {
                "cost_request": request,
                "cut_request": threshold,
                "cost_ack": ack,
                "cut_ack": cutoff,
                "oof_precision": ppv,
                "oof_recall": recall,
                "oof_ack_recall": ack_recall,
                "oof_strict": strict,
                "oof_utility": utility,
                "target": precision,
                "feasible": ppv >= precision and recall >= SETTINGS["min_training_recall"],
            }
            results.append((key, rule))
    return max(results, key=lambda x: x[0])[1]


def fetch(arm, group, expected):
    path = score_path(arm, group)
    weights = path.with_suffix(".weights.npz")
    with np.load(path, allow_pickle=False) as source:
        if (
            json.loads(source["stamp"].item()) != provenance(arm, group)
            or checksum(weights) != source["weights"].item()
        ):
            raise ValueError("Training provenance changed")
        if not np.array_equal(source["ids"], expected):
            raise ValueError("Unexpected held-out order")
        views = {v: source[v].astype(np.float64) for v in branches(arm, group)}
        for value in views.values():
            if value.shape != (len(SPEC["model"]["seeds"]), len(expected), 3) or not np.isfinite(value).all():
                raise ValueError("Invalid held predictions")
        heads = {k: source[k].tolist() for k in ("coarse", "auxiliary")}
        losses = source["loss"]
        if not np.isfinite(losses).all():
            raise ValueError("Invalid loss")
    return views, heads, {"scores": checksum(path), "weights": checksum(weights), "loss": losses.tolist()}


def read(arm):
    train = rows("train")
    keys = identities(train)
    seeds = SPEC["model"]["seeds"]
    raw = np.full((len(seeds), len(train), 3), np.nan)
    fingerprints = {}
    for group in FOLDS:
        if not group:
            continue
        _, indices = divide(train, group, keys)
        data, _, fingerprints[group] = fetch(arm, group, [train[i]["id"] for i in indices])
        if np.isfinite(raw[:, indices]).any():
            raise ValueError("Held row reused")
        raw[:, indices] = data["held"]
    if not np.isfinite(raw).all():
        raise ValueError("Missing out-of-fold scores")
    labels, pairs = supervision(train)
    dev_ids = [r["id"] for r in rows("dev")]
    dev, heads, fingerprints[0] = fetch(arm, 0, dev_ids)
    return dev_ids, dev, raw, labels, pairs, heads, fingerprints


def policy_parameters(raw, labels, pairs, primary):
    w = params(raw, labels)
    p, *_ = transform(raw, w)
    settings = {
        str(q): choose(p, labels, pairs, q, SETTINGS["costs"])
        for q in SETTINGS["request_precision_targets"]
        if primary or q == SETTINGS["main"]
    }
    if primary:
        settings["unit"] = choose(p, labels, pairs, SETTINGS["main"], [1])
    return w, settings


def run(arm):
    ids, dev, raw, labels, pairs, heads, files = read(arm)
    weights, rules = policy_parameters(raw.mean(0), labels, pairs, True)
    key = str(SETTINGS["main"])
    decisions = {}
    for variant, values in dev.items():
        posterior, choice, reply = transform(values.mean(0), weights)
        paths = rules if variant == "dev" else {key: rules[key]}
        decisions[variant] = {
            "posterior": posterior[:, 1].tolist(),
            "choice": choice.tolist(),
            "reply": reply.tolist(),
            "actions": {name: actions(posterior, rule).tolist() for name, rule in paths.items()},
        }
    seeds = {}
    for j, seed in enumerate(SPEC["model"]["seeds"]):
        w, r = policy_parameters(raw[j], labels, pairs, False)
        post, choice, reply = transform(dev["dev"][j], w)
        seeds[seed] = {
            "weights": w.tolist(),
            "rule": r[key],
            "actions": actions(post, r[key]).tolist(),
            "choice": choice.tolist(),
            "reply": reply.tolist(),
        }
    out = {
        "arm": arm,
        "protocol": PIN,
        "inputs": INPUTS,
        "ids": ids,
        "files": files,
        "code": code(["mapaction_calibrate", "mapaction_design", "mapaction_model", "mapaction_fit"]),
        "heads": heads,
        "seeds": seeds,
        "weights": weights.tolist(),
        "rules": rules,
        "scores": decisions,
    }
    path = OUT / "predictions" / (arm + ".json")
    save(path, json.dumps(out, sort_keys=True, allow_nan=False).encode())
    return {"arm": arm, "sha256": checksum(path), "selected": rules[key]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=SPEC["arms"])
    start = perf_counter()
    report(start, **run(parser.parse_args().arm))
