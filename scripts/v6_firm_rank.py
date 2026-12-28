import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

DESIGN = Path("experiments/encoder_v6/firm_transfer_plan.json")
SPEC = json.loads(DESIGN.read_bytes())
CFG = SPEC["rank"]
EPS = CFG["eps"]
PRIMARY = SPEC["features"]["primary"]
COMPARATORS = SPEC["features"]["comparators"]


def orientation():
    n = SPEC["design"]["train"]
    flips = np.ones(n)
    flips[np.random.default_rng(CFG["seed"]).choice(n, n // 2, replace=False)] = -1
    return flips


def validate_pairs(pairs, n):
    if (
        n < 2
        or pairs.shape != (n // 2, 2)
        or pairs.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(n))
    ):
        raise ValueError("Expected a complete partition into pairs")


def matrix(blocks):
    sizes = []
    n = None
    for x in blocks:
        if x.ndim != 2 or not x.size or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError("Invalid feature block")
        if n is not None and len(x) != n:
            raise ValueError("Rows are not aligned")
        n = len(x)
        sizes.append(x.shape[1])
    if not sizes:
        raise ValueError("Missing feature blocks")
    return np.concatenate(blocks, axis=1, dtype=np.float64), np.array(sizes)


def fit(blocks, pairs, randomized=False):
    x, widths = matrix(blocks)
    if len(x) != 2 * SPEC["design"]["train"]:
        raise ValueError("Only registered synthetic training pairs can be used")
    validate_pairs(pairs, len(x))
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1e-5) * np.sqrt(len(widths) * np.repeat(widths, widths))
    z = (x - center) / scale
    d = z[pairs[:, 0]] - z[pairs[:, 1]]
    y = 2 * (orientation() if randomized else np.ones(len(d)))
    alpha = np.linalg.solve(d @ d.T + len(d) * CFG["l2"] * np.eye(len(d)), y)
    return {"center": center, "scale": scale, "weights": d.T @ alpha, "widths": widths}


def predict(blocks, state):
    x, widths = matrix(blocks)
    if (
        set(state) != {"center", "scale", "weights", "widths"}
        or not np.array_equal(state["widths"], widths)
        or any(
            state[k].shape != (x.shape[1],) or not np.isfinite(state[k]).all()
            for k in ["center", "scale", "weights"]
        )
        or np.any(state["scale"] <= 0)
    ):
        raise ValueError("Incompatible trained head")
    return ((x - state["center"]) / state["scale"]) @ state["weights"]


def posterior(scores):
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected a finite score per utterance")
    p = expit(2 * scores.astype(float))
    return np.column_stack([p, 1 - p])


def margins(scores, pairs, groups):
    validate_pairs(pairs, len(scores))
    if (
        scores.ndim != 1
        or scores.dtype.kind not in "fi"
        or not np.isfinite(scores).all()
        or groups.shape != (len(pairs),)
    ):
        raise ValueError("Expected one signed score per clip and one cluster per pair")
    return scores[pairs].astype(float) * [1, -1]


def metrics(scores, pairs, groups):
    v = margins(scores, pairs, groups)
    signed = v.sum(1)
    return {
        "pairs": len(pairs),
        "scripts": len(set(groups)),
        "direction": int((signed > EPS).sum()),
        "both": int((v > EPS).all(1).sum()),
        "reversed": int((v < -EPS).all(1).sum()),
        "individual": int((v > EPS).sum()),
        "ties": int((np.abs(signed) <= EPS).sum()),
        "margin": float(signed.mean()),
        "brier": float(np.square(expit(-2 * v)).mean()),
    }


def exact(differences):
    if differences.shape != (8,) or not np.isfinite(differences).all():
        raise ValueError("Expected eight script-level contrasts")
    null = np.array(list(itertools.product([-1, 1], repeat=8))) @ differences
    return float((null >= differences.sum()).mean())


def paired_test(scores, control, pairs, groups):
    a = margins(scores, pairs, groups)
    b = margins(control, pairs, groups)
    scripts, counts = np.unique(groups, return_counts=True)
    if len(scripts) != 8 or not np.all(counts == 2):
        raise ValueError("Expected both recording slots in each of eight scripts")

    def compare(x, y):
        diff = x.astype(int) - y.astype(int)
        clusters = np.array([diff[groups == k].sum() for k in scripts])
        return {
            "delta": int(diff.sum()),
            "wins": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()),
            "one_sided": exact(clusters),
        }

    return compare(a.sum(1) > EPS, b.sum(1) > EPS) | {
        "both": compare((a > EPS).all(1), (b > EPS).all(1))
    }


def gate(panel, val_directions, asr_pass):
    if not {PRIMARY, *COMPARATORS} <= panel.keys():
        raise ValueError("Every comparison is required")
    g = CFG["gate"]
    head = panel[PRIMARY]
    return bool(
        asr_pass
        and val_directions == g["required_both_val_directions"]
        and head["direction"] >= g["min_direction"]
        and head["both"] >= g["min_both"]
        and all(
            head["direction"] - panel[k]["direction"]
            >= g["min_direction_gain_over_every_comparator"]
            for k in COMPARATORS
        )
    )
