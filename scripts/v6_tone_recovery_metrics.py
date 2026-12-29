from fractions import Fraction

import numpy as np

from scripts import v6_quartet_contrasts as quartet
from scripts import v6_tone_recovery_probe as probe


METRICS = probe.CFG["metrics"]
GATE = probe.CFG["positive_control"]
COMPARISON = probe.CFG["comparison"]
ARMS = (*COMPARISON["primary"], *COMPARISON["secondary_controls"])
LEFT, RIGHT = np.triu_indices(4, 1)
PAIR_SCALE = 1 << (len(LEFT) - 1).bit_length()


def _pairs(valid):
    return valid[:, LEFT] & valid[:, RIGHT]


def grade(values, valid):
    if (
        valid.dtype != np.bool_ or valid.shape != (len(valid), 4)
        or values.shape[-3:] != (len(valid), 4, 4)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected finite four-code scores and a validity mask")
    own = values.diagonal(axis1=-2, axis2=-1)
    wins = own[..., None] - values > METRICS["margin"]
    top = (wins | np.eye(4, dtype=bool)).all(axis=-1) & valid
    both = wins[..., LEFT, RIGHT] & wins[..., RIGHT, LEFT] & _pairs(valid)
    return top, both


def summary(scores):
    top, both = grade(scores.values, scores.valid)
    eligible = int(_pairs(scores.valid).sum())
    answers = int(scores.valid.sum())
    return {
        "answers": top.size,
        "eligible_answers": answers,
        "abstained_answers": top.size - answers,
        "top1_count": int(top.sum()),
        "top1": float(top.mean()),
        "pairs": both.size,
        "eligible_pairs": eligible,
        "abstained_pairs": both.size - eligible,
        "pair_coverage": eligible / both.size,
        "both_count": int(both.sum()),
        "both": float(both.mean()),
    }


def compare(left, right, components):
    a = grade(left.values, left.valid)[1]
    b = grade(right.values, right.valid)[1]
    _, groups, counts = np.unique(components, return_inverse=True, return_counts=True)
    if a.shape != b.shape or len(components) != len(a) or len(counts) < 2:
        raise ValueError("Need matched rows from at least two development components")
    difference = a.astype(np.int64) - b
    net = int(difference.sum())
    totals = difference.sum(1) / PAIR_SCALE
    bounds = quartet._paired_intervals(
        {"both": totals}, groups, counts, METRICS["draws"], METRICS["seed"]
    )[0] * PAIR_SCALE / len(LEFT)
    common = _pairs(left.valid & right.valid)
    shared = int(common.sum())
    shared_net = int(difference[common].sum())
    return {
        "components": len(counts),
        "pairs": a.size,
        "left_only": int((a & ~b).sum()),
        "right_only": int((b & ~a).sum()),
        "both_correct": int((a & b).sum()),
        "neither_correct": int((~a & ~b).sum()),
        "net_count": net,
        "delta": net / a.size,
        "low": float(bounds[1]),
        "high": float(bounds[2]),
        "common_pairs": shared,
        "common_net_count": shared_net,
        "common_delta": shared_net / shared if shared else None,
    }


def permutation_summary(counts, observed, pairs):
    draws = probe.RIDGE["shuffles"]
    if counts.shape != (draws,) or counts.min() < 0 or counts.max() > pairs:
        raise ValueError("Expected one within-query null count per label permutation")
    higher = int((counts >= observed).sum())
    threshold = int(np.quantile(counts, 0.95, method="inverted_cdf"))
    return {
        "draws": draws,
        "pairs_per_draw": pairs,
        "mean_both": float(counts.mean() / pairs),
        "p95_count": threshold,
        "p95": threshold / pairs,
        "at_least_observed": higher,
        "upper_tail_p": (higher + 1) / (draws + 1),
    }


def _report(views):
    body = views["body"]
    rows = {key: summary(scores) for key, scores in views.items()}
    counts = grade(body.shuffled, body.valid)[1].sum(axis=(-2, -1))
    null = permutation_summary(counts, rows["body"]["both_count"], rows["body"]["pairs"])
    return {"views": rows, "null": null}


def positive_gate(body, null, paired):
    def meets(numerator, denominator, name):
        return Fraction(numerator, denominator) >= Fraction(str(GATE[name]))

    checks = {
        "coverage": meets(body["eligible_pairs"], body["pairs"], "minimum_body_pair_coverage"),
        "top1": meets(body["top1_count"], body["answers"], "minimum_body_top1"),
        "above_shuffled_p95": body["both_count"] > null["p95_count"],
    }
    for name in GATE["strictly_positive_lower_95"]:
        checks["gain_vs_" + name] = meets(
            paired[name]["net_count"], body["pairs"], "minimum_body_both_delta"
        )
        checks["lower_vs_" + name] = paired[name]["low"] > 0
    return {"checks": checks, "passed": all(checks.values())}


def references(train, dev):
    rows = tuple(q.replies for q in dev)
    scores, support = probe.predict(train, dev, {"references": rows})
    views = scores["references"]
    report = _report(views)
    components = np.asarray([q.component for q in dev])
    paired = {
        name: compare(views["body"], views[name], components)
        for name in GATE["strictly_positive_lower_95"]
    }
    return {
        **report,
        "support": support,
        "paired": paired,
        "gate": positive_gate(report["views"]["body"], report["null"], paired),
    }


def generations(train, dev, panels):
    if set(panels) != set(ARMS):
        raise ValueError("Expected all six locked generation arms")
    for name in ("shared", "zero"):
        if any(len(set(row)) != 1 for row in panels[name]):
            raise ValueError("An unconditioned arm changed with cue")
    scores, support = probe.predict(train, dev, panels)
    arms = {}
    for name, views in scores.items():
        body = views["body"]
        identical = np.asarray([
            [row[i] == row[j] for i, j in zip(LEFT, RIGHT, strict=True)]
            for row in panels[name]
        ])
        if (identical & grade(body.values, body.valid)[1]).any():
            raise ValueError("Identical answers received strict pair credit")
        arms[name] = _report(views)
    components = np.asarray([q.component for q in dev])
    paired = {
        name: compare(scores["context"]["body"], scores[name]["body"], components)
        for name in ARMS[1:]
    }
    return {"support": support, "arms": arms, "paired": paired}
