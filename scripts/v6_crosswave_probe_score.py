from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts import v6_persian_probe_score as original
from scripts.v6_crosswave_probe_bind import CFG, PLAN_SHA, PRED, REPLAY, data, prior, teacher
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed

CODE = Path("scripts/v6_persian_probe_score.py")


def forecasts(rows, mode, inputs, locked):
    splits = prior.probe.folds(rows, mode)
    if set(locked) != set(CFG["baselines"]):
        raise ValueError("Expected all original Persian arms including the teacher")
    held = {}
    for arm, trials in locked.items():
        held[arm] = []
        for i, (trial, split) in enumerate(zip(trials, splits, strict=True)):
            path = prior.ROOT / mode / arm / f"{i:02d}.npz"
            spec = inputs | {
                "mode": mode, "arm": arm, "number": i,
                "indices": list(map(data.fingerprint, split)),
            }
            values, sha = prior.record(path, spec, split)
            if trial != {
                "hash": sha, "held": len(split[2]), "validation": len(split[1]),
                "fit": len(split[0]), "selection": values["selection"].tolist(),
            }:
                raise ValueError("Prior validation selection or probability archive changed")
            held[arm].append(values)
    return held


def reproduce(rows, inputs):
    predictions = committed(teacher.PRED)
    if (
        predictions["inputs"] != inputs
        or predictions["inputs"] != prior.marker()
        or set(predictions["trials"]) != set(CFG["protocols"])
    ):
        raise ValueError("Changed previous supervised trial inventory")
    held = {}
    previous = {}
    for mode in CFG["protocols"]:
        held[mode] = forecasts(rows, mode, inputs, predictions["trials"][mode])
        previous[mode] = original.evaluate(rows, held[mode], mode)
    expected = {
        "source": pin(teacher.PRED),
        "protocol": pin(teacher.PLAN),
        "code": pin(CODE),
        "order": list(data.ROLES),
        "metrics": previous,
        "paper": CFG["paper"],
        "seen_earlier": len(rows),
        "paired_uncertainty": original.RULE["uncertainty"],
        "passed": previous[original.RULE["protocol"]]["passed"],
        "scale_claim": False,
        "deploy": False,
    }
    if committed(teacher.RESULT) != expected:
        raise ValueError("Prior metrics, paired draws or validation populations differ")
    return held, previous


def evaluate(rows, mode, held, earlier, reference):
    if set(held) != set(CFG["arms"]) or set(earlier) != set(CFG["baselines"]):
        raise ValueError("Missing planned comparison")
    splits = prior.probe.folds(rows, mode)
    test = np.concatenate([fold[2] for fold in splits])
    speakers, actors = np.unique([rows[i].speaker for i in test], return_inverse=True)
    y = np.asarray([data.AXES.index(rows[i].label) for i in test], dtype=np.int64)
    if (
        data.fingerprint(test) != reference["order"]
        or np.unique(test).size != len(test)
        or reference["sample_count"] != len(test)
        or reference["speakers"] != len(speakers)
        or reference["by_class"] != np.bincount(y, minlength=6).tolist()
    ):
        raise ValueError("Unmatched out-of-fold population")
    models = {}
    for arm, parts in (earlier | held).items():
        for values, split in zip(parts, splits, strict=True):
            prior.validate(values, split)
        p = np.concatenate([v["prob"] for v in parts], axis=1)
        models[arm] = original.analyze(p, y, actors)
    if {k: models[k][0] for k in earlier} != reference["models"]:
        raise ValueError("Changed per-seed baseline comparison")
    rule = CFG["endpoint"]
    uncertainty = rule["uncertainty"]
    weights, rejected = original.prior.draws(
        models["cross"][1][:, :, 0], uncertainty["draws"], uncertainty["seed"]
    )
    if (
        data.fingerprint(weights) != reference["draw_hash"]
        or rejected != reference["bootstrap_resampled"]
        or {
            key: original.compare(models["gated"], models[key], weights)
            for key in earlier if key != "gated"
        } != reference["gated_minus"]
    ):
        raise ValueError("Paired test-speaker draws or prior contrasts did not reproduce")
    cross = {
        arm: original.compare(models["cross"], pair, weights)
        for arm, pair in models.items() if arm != "cross"
    }
    return {
        **{k: reference[k] for k in (
            "order", "sample_count", "speakers", "by_class", "folds",
            "bootstrap_resampled", "draw_hash",
        )},
        "models": {arm: pair[0] for arm, pair in models.items()},
        "cross_minus": cross,
        "x15_minus_wf8": original.compare(models["x15"], models["wf8"], weights),
        "x15_minus_teacher": original.compare(models["x15"], models["teacher"], weights),
        "acoustic_only_minus_gated": original.compare(
            models["acoustic_only"], models["gated"], weights
        ),
        "passed": original.passed(cross["gated"]) if mode == rule["protocol"] else None,
    }


def score(rows, held, inputs, seals):
    if (
        seals.get(PRED) != pin(PRED) or seals.get(REPLAY) != pin(REPLAY)
        or set(held) != set(CFG["protocols"])
    ):
        raise ValueError("Require committed forecasts and exact first-fold replay")
    earlier, baseline = reproduce(rows, inputs["prior"])
    metrics = {
        mode: evaluate(rows, mode, held[mode], earlier[mode], baseline[mode])
        for mode in CFG["protocols"]
    }
    return {
        "protocol": PLAN_SHA, "scope": CFG["scope"], "seen_earlier": len(rows),
        "source": seals[PRED], "replay": seals[REPLAY], "prior": pin(teacher.RESULT),
        "direct": inputs["direct"], "order": list(data.ROLES),
        "endpoint": CFG["endpoint"], "metrics": metrics, "paper": CFG["paper"],
        "passed": metrics[CFG["endpoint"]["protocol"]]["passed"],
        "scale_claim": False, "promote": False, "deploy": False,
    }
