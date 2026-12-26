from __future__ import annotations

import json
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from scripts.maptask_download import ROOT, WORK, checksum, read_checked, save
from scripts.maptask_open import (
    CORPUS,
    FOLDS,
    HEADS,
    INPUTS,
    OPEN,
    SPEC,
    SPEC_SHA,
    file_prefix,
    jobs,
    partition,
)
from scripts.maptask_report import DIR, encode

LOCK = DIR / "maptask_open_lock.json"
BUDGETS = tuple(SPEC["cutoffs"]["budgets"])


def labels_and_groups(rows):
    labels = read_checked(WORK / "train" / "labels.jsonl", CORPUS["parts"]["train"]["sha256"]["labels"])
    tags = np.empty(len(rows), dtype=np.int8)
    instruction = np.zeros(len(rows), dtype=bool)
    folds = np.empty(len(rows), dtype=np.int8)
    with (WORK / "train" / "metadata.jsonl").open("rb") as meta:
        for i, (r, line, raw) in enumerate(zip(rows, labels.splitlines(), meta, strict=True)):
            label = json.loads(line)
            m = json.loads(raw)
            if r.id != label["id"] or r.id != m["id"] or r.label != label["target"]:
                raise ValueError("Mismatched outcome identities")
            tags[i] = r.label if r.label is not None else -1
            instruction[i] = label["act"] == "instruct"
            folds[i] = int(m["group"][1])
    if set(folds) != set(FOLDS) or not np.all(tags[instruction] == -1):
        raise ValueError("Unknown train fold or conflicting labels")
    return tags, instruction, folds


def sigmoid_fit(values, labels):
    if len(set(labels)) != 2 or not np.isfinite(values).all():
        raise ValueError("Both classes and finite held logits required")

    def loss(params):
        slope, bias = params
        raw = values * slope + bias
        err = expit(raw) - labels
        return float(np.sum(np.logaddexp(0, raw) - raw * labels) + 0.5 * slope**2), np.array(
            [values @ err + slope, err.sum()]
        )

    result = minimize(
        loss, np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0, None), (None, None)], jac=True
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Unsuccessful grouped calibration")
    return result.x


def held_predictions(source, head, train_ids, dev_ids, folds, manifest):
    oof = np.full(len(train_ids), np.nan)
    ensemble = np.zeros(len(dev_ids))
    for fold in FOLDS:
        stem = file_prefix(source, fold, head)
        path = stem.with_suffix(".json")
        data = json.loads(path.read_bytes())
        if (data["protocol"], data["input"], data["held"], data["head"]) != (SPEC_SHA, source, fold, head):
            raise ValueError("Changed head specification")
        stats = data["stats"]
        if checksum(stem.with_suffix(".npz")) != stats["checkpoint"]:
            raise ValueError("Changed checkpoint")
        for part in ("train", "dev"):
            if stats[part + "_manifest"] != CORPUS["parts"][part]["sha256"]["manifest"]:
                raise ValueError("Mismatched source fingerprint")
            key = part + "/" + source
            if key in manifest["features"] and stats[part + "_features"] != manifest["features"][key]:
                raise ValueError("Mismatched embeddings")
        idx = np.flatnonzero(folds == fold)
        if list(data["oof"]) != [train_ids[i] for i in idx] or list(data["dev"]) != dev_ids:
            raise ValueError("Incomplete or misordered calibration predictions")
        oof[idx] = list(data["oof"].values())
        ensemble += np.fromiter(data["dev"].values(), dtype=float, count=len(dev_ids)) / len(FOLDS)
        key = str(path.relative_to(OPEN))
        manifest["fits"][key] = checksum(path)
        if not stats["optimization"]["success"]:
            manifest["iteration_limit"].append(key)
    if not np.isfinite(oof).all() or not np.isfinite(ensemble).all():
        raise ValueError("Missing or nonfinite held logits")
    return oof, ensemble


def calibrate(source, train_ids, dev_ids, folds, tags, manifest):
    train_values = {}
    dev_values = {}
    diagnostics = {}
    for head in HEADS:
        if (source, FOLDS[0], head) not in jobs():
            continue
        oof, dev = held_predictions(source, head, train_ids, dev_ids, folds, manifest)
        eligible = tags != -1 if head in {"choice", "paired"} else np.ones(len(tags), dtype=bool)
        labels = (tags != -1) if head == "scope" else tags == int(head != "acknowledge")
        slope, bias = sigmoid_fit(oof[eligible], labels[eligible])
        train_values[head] = expit(slope * oof + bias)
        dev_values[head] = expit(slope * dev + bias)
        diagnostics[head] = {
            "slope": float(slope),
            "bias": float(bias),
            "eligible": int(eligible.sum()),
            "fitted_brier": float(np.mean((train_values[head][eligible] - labels[eligible]) ** 2)),
        }
    return train_values, dev_values, diagnostics


def combine(values):
    scope = values["scope"]
    ordinary = values["choice"]
    paired = values["paired"]
    result = {
        "joint": (scope * paired, scope * (1 - paired)),
        "ordinary": (scope * ordinary, scope * (1 - ordinary)),
    }
    if "request" in values:
        result["direct"] = (values["request"], values["acknowledge"])
        result["threshold_only"] = (ordinary, 1 - ordinary)
    return result


def upper_cut(data, budget):
    if not 0 < budget < 1 or not len(data) or not np.isfinite(data).all():
        raise ValueError("Invalid calibration bucket")
    rank = int(np.floor(len(data) * budget))
    return float(np.partition(data, len(data) - 1 - rank)[len(data) - 1 - rank])


def thresholds(pair, tags, instruction, budget):
    request, ack = pair
    r = max(upper_cut(request[index], budget) for index in (tags != 1, tags == -1, instruction))
    a = max(upper_cut(ack[index], budget) for index in (tags == -1, tags == 1))
    return r, a


def prepare():
    read_checked(DIR / "maptask_dev.json", SPEC["frozen_binary_development"])
    train, _ = partition("train")
    dev, _ = partition("dev")
    tags, instruction, folds = labels_and_groups(train)
    train_ids = [r.id for r in train]
    dev_ids = [r.id for r in dev]
    features = {
        part + "/" + source: checksum(WORK / "embeddings" / part / (source + ".npz"))
        for source in INPUTS
        if source in ("frames", "alpha157")
        for part in ("train", "dev")
    }
    manifest = {
        "fits": {},
        "features": features,
        "iteration_limit": [],
        "protocol": SPEC_SHA,
        "heads": {},
        "policies": {},
        "dev_n": len(dev_ids),
        "oof_n": len(train_ids),
    }
    for source in INPUTS:
        a, b, params = calibrate(source, train_ids, dev_ids, folds, tags, manifest)
        manifest["heads"][source] = params
        training = combine(a)
        for policy, values in combine(b).items():
            name = source + "/" + policy
            cuts = {str(x): thresholds(training[policy], tags, instruction, x) for x in BUDGETS}
            payload = {"name": name, "ids": dev_ids, "request": values[0].tolist(), "ack": values[1].tolist()}
            path = OPEN / "scores" / (name + ".json")
            save(path, json.dumps(payload, sort_keys=True, allow_nan=False).encode())
            manifest["policies"][name] = {"cuts": cuts, "sha256": checksum(path)}
    if len(manifest["fits"]) != len(tuple(jobs())):
        raise ValueError("Missing fitted branches")
    manifest["code"] = {
        k: checksum(ROOT / "scripts" / ("maptask_" + k + ".py"))
        for k in ("open", "open_calibration", "open_report", "eval", "probe")
    }
    return manifest


def main():
    start = perf_counter()
    data = prepare()
    save(LOCK, encode(data))
    print(
        json.dumps(
            {
                "sha256": checksum(LOCK),
                "fits": len(data["fits"]),
                "policies": len(data["policies"]),
                "capped": data["iteration_limit"],
                "seconds": round(perf_counter() - start, 4),
            }
        )
    )


if __name__ == "__main__":
    main()
