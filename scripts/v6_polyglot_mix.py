from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPEC = Path("experiments/encoder_v6/polyglot_plan.json")
PLAN = json.loads(SPEC.read_bytes())
CONFIG = PLAN["readout"]
ARMS = CONFIG["arms"]
PRIMARY = CONFIG["primary"]
REFERENCE = CONFIG["baselines"]
NAMES = tuple(
    dict.fromkeys(
        CONFIG["views"]
        + [v for structure in ARMS.values() for group in structure for v in group.split("+")]
    )
)


def validate_design(names, rank):
    if (
        set(names) != set(NAMES)
        or len(names) != len(NAMES)
        or rank != 192
        or CONFIG["views"] != ["small", "wide_delta"]
        or CONFIG["slots"] != 3
        or any(len(group) != 3 for group in ARMS.values())
        or PRIMARY != "fusion.self"
        or any(len(slot.split("+")) not in (1, 2) for group in ARMS.values() for slot in group)
    ):
        raise ValueError("Wrong fusion budget")


def join(values, arm, rank=192):
    if (
        set(values) != set(NAMES)
        or arm not in ARMS
        or type(rank) is not int
        or rank < 2
        or rank % 2
        or not isinstance(values["small"], np.ndarray)
        or values["small"].ndim != 2
        or not len(values["small"])
    ):
        raise ValueError("Missing or invalid acoustic views")
    shape = (len(values["small"]), rank)
    if any(
        type(x) is not np.ndarray
        or x.shape != shape
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        for x in values.values()
    ):
        raise ValueError("Incompatible acoustic projections")
    pieces = [values[key] for key in CONFIG["views"]]
    for slot in ARMS[arm]:
        group = slot.split("+")
        if len(group) not in (1, 2):
            raise ValueError("Each fusion slot takes exactly one or two views")
        width = rank // len(group)
        pieces.extend(values[key][:, :width] for key in group)
    joined = np.concatenate(pieces, axis=1)
    if joined.shape != (shape[0], rank * 5):
        raise ValueError("Invalid projection budget")
    return joined


def conditions(names):
    if tuple(names) != ("self", "foreign", "empty", "repeated_current"):
        raise ValueError("Changed history modes")
    keys = [f"{arm}.{name}" for arm in ARMS for name in names] + REFERENCE
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate readout name")
    return keys


def comparisons(names):
    return [
        k
        for k in conditions(names)
        if k != PRIMARY and (k.startswith("fusion.") or k.endswith(".self"))
    ]


def supported(rows, domains, repeats):
    if set(rows) != {*domains, "equal_domain"} or len(set(domains)) != 3 or repeats != 10000:
        raise ValueError("Missing transfer evidence")
    for estimate in rows.values():
        for key in ("listener_ce", "majority_accuracy"):
            metric = estimate[key]
            lower, upper = metric["ci"]
            if (
                metric["valid"] != repeats
                or not np.isfinite([metric["delta"], lower, upper]).all()
                or not lower <= metric["delta"] <= upper
            ):
                raise ValueError("Invalid paired listener interval")
    return bool(rows["equal_domain"]["listener_ce"]["ci"][1] < 0)


def gates(rows, domains, names, repeats):
    rule = PLAN["metrics"]["pass"]
    if set(rows) != set(comparisons(names)):
        raise ValueError("Incomplete listener contrasts")
    evidence = {k: supported(panel, domains, repeats) for k, panel in rows.items()}
    target = rows[rule["margin_against"]]
    equal = target["equal_domain"]
    wins = sum(int(target[d]["listener_ce"]["delta"] < 0) for d in domains)
    material = bool(equal["listener_ce"]["delta"] <= -rule["ce_improvement_at_least"])
    majority = bool(equal["majority_accuracy"]["delta"] >= rule["majority_delta_at_least"])
    passed = (
        material
        and majority
        and wins >= rule["positive_domains_vs_late"]
        and all(evidence[k] for k in rule["ce_upper_bound_below_zero_vs"])
    )
    claims = PLAN["metrics"]["attribution"]
    return {
        "passed": passed,
        "wins": wins,
        "material": material,
        "majority": majority,
        "supported": evidence,
        **{
            k: passed and all(evidence[key] for key in ([v] if isinstance(v, str) else v))
            for k, v in claims.items()
        },
    }
