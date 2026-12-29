from fractions import Fraction

import numpy as np

from scripts import v6_quartet_contrasts as quartet
from scripts import v6_tone_metrics as prior


ARMS = ("context", "branch", "rotated")
CONTROLS = ("context", "rotated")
QUERIES = 73
CAP = 192
RESERVED = 248044
PAIRS = len(quartet.FIRST)
BINARY_PAIR_SCALE = 1 << (PAIRS - 1).bit_length()
CHECKS = {
    "strictly_positive_lower_bounds": [
        "likelihood.both vs frozen context",
        "overlap.both vs frozen context",
        "overlap.both vs rotation",
    ],
    "max_increase_empty_or_capped_vs_frozen_context": 0.05,
    "max_increase_trigram_repetition_vs_frozen_context": 0.05,
}
UNCERTAINTY = {
    "unit": "retained query",
    "cluster": "original pretoken connected component",
    "draws": 10000,
    "seed": 291780,
    "method": (
        "paired component resampling with replacement, same draws for all arms, "
        "query-weighted means, pointwise 2.5 and 97.5 linear percentiles"
    ),
}


def _registration(plan):
    if not isinstance(plan, dict) or not all(
        isinstance(plan.get(k), dict) for k in ("population", "controller", "evaluation")
    ):
        raise ValueError("Expected the full P37 plan")
    evaluation = plan["evaluation"]
    if (
        plan.get("study") != "tone_branch"
        or plan.get("stage") != "P37"
        or plan["population"].get("dev") != QUERIES
        or plan["population"].get("order") != ["neutral", "happy", "sad", "angry"]
        or plan["controller"].get("vocab") != prior.VOCAB
        or plan["controller"].get("reserved_start") != RESERVED
        or evaluation.get("arms") != ["tone_readout.context", "tone_branch", "tone_branch.rotated"]
        or evaluation.get("dev_queries") != QUERIES
        or evaluation.get("max_dev_greedy_paths") != QUERIES * 4 * len(ARMS)
        or evaluation.get("max_dev_teacher_paths") != QUERIES * 16 * len(ARMS)
        or evaluation.get("pairs_per_query") != PAIRS
        or evaluation.get("total_pairs_per_arm") != QUERIES * PAIRS
        or evaluation.get("strict_difference") != quartet.MARGIN
        or evaluation.get("primary") != prior.PRIMARY
        or evaluation.get("checks") != CHECKS
        or evaluation.get("uncertainty") != UNCERTAINTY
        or evaluation.get("promote") is not False
    ):
        raise ValueError("Changed P37 cohort, controls or scoring rules")


def _validate(likelihood, generated, targets, components, stops, decode):
    if (
        not callable(decode)
        or not isinstance(stops, list)
        or len(stops) != 2
        or any(type(i) is not int or not 0 <= i < prior.VOCAB for i in stops)
        or stops[0] == stops[1]
    ):
        raise ValueError("Expected a decoder and two distinct in-vocabulary stop IDs")
    prior._array(targets, np.int64, (QUERIES, 4, CAP))
    prior._array(components, np.int64, (QUERIES,))
    if (components < 0).any() or np.unique(components).size < 2:
        raise ValueError("Expected at least two nonnegative component IDs")
    lengths, _ = prior._lengths(targets, stops)
    if (
        (lengths == 0).any()
        or not (targets == stops[0]).any(axis=-1).all()
        or ((targets >= RESERVED) & (targets != stops[0])).any()
        or (targets[:, quartet.FIRST] == targets[:, quartet.SECOND]).all(axis=-1).any()
    ):
        raise ValueError("Expected four distinct lexical targets ending in the first stop")
    for panel in (likelihood, generated):
        if (
            not isinstance(panel, dict)
            or panel.keys() != set(ARMS)
            or any(type(name) is not str for name in panel)
        ):
            raise ValueError("Expected exactly context, branch and rotated")
    generation = {}
    for name in ARMS:
        x, ids = likelihood[name], generated[name]
        prior._array(x, np.float64, (QUERIES, 4, 4))
        prior._array(ids, np.int64, targets.shape)
        if not np.isfinite(x).all() or (x > 0).any():
            raise ValueError("Expected finite nonpositive full-normalizer mean log probabilities")
        generation[name] = prior._lengths(ids, stops)
    return lengths, generation


def _both(scores):
    i, j = quartet.FIRST, quartet.SECOND
    return ((scores[:, i, i] - scores[:, i, j]) > quartet.MARGIN) & (
        (scores[:, j, j] - scores[:, j, i]) > quartet.MARGIN
    )


def _counts(branch, control):
    return {
        "branch_count": int(branch.sum()),
        "control_count": int(control.sum()),
        "branch_only": int((branch & ~control).sum()),
        "control_only": int((control & ~branch).sum()),
        "both_correct": int((branch & control).sum()),
        "neither_correct": int((~branch & ~control).sum()),
    }


def _bootstrap_values(key, values):
    if key in ("both", "direction"):
        return np.rint(values * PAIRS) / BINARY_PAIR_SCALE
    return values.astype(np.float64, copy=False)


def _summarize(likelihood, overlap, components, draws, seed):
    _, group, counts = np.unique(components, return_inverse=True, return_counts=True)
    result = {
        "queries": len(components),
        "components": len(counts),
        "pairs": len(components) * PAIRS,
        "rows": len(components) * 4,
        "draws": draws,
        "seed": seed,
        "margin": quartet.MARGIN,
        "focus": "branch",
    }
    differences = {}
    for domain, scores in (("likelihood", likelihood), ("overlap", overlap)):
        grades = {name: quartet._grade(scores[name]) for name in ARMS}
        successes = {name: _both(scores[name]) for name in ARMS}
        absolute, paired = {}, {}
        for name, row in grades.items():
            absolute[name] = {key: float(quartet._scaled_mean(x)) for key, x in row.items()}
            absolute[name]["both_count"] = int(successes[name].sum())
            absolute[name]["both"] = absolute[name]["both_count"] / result["pairs"]
            absolute[name]["top1_count"] = int((row["top1"] * 4).sum())
            absolute[name]["assignment_count"] = int(row["assignment"].sum())
        for name in CONTROLS:
            paired[name] = {"both": _counts(successes["branch"], successes[name])}
            for key, values in grades["branch"].items():
                differences[domain, name, key] = _bootstrap_values(key, values) - _bootstrap_values(
                    key, grades[name][key]
                )
        result[domain] = {"arms": absolute, "paired": paired}

    intervals = quartet._paired_intervals(differences, group, counts, draws, seed)
    for (domain, name, key), interval in zip(differences, intervals, strict=True):
        if key in ("both", "direction"):
            interval = interval * BINARY_PAIR_SCALE / PAIRS
        delta, low, high = map(float, interval)
        result[domain]["paired"][name].setdefault(key, {}).update(delta=delta, low=low, high=high)
    return result


def _gate(metrics, arms):
    checks = {}
    bounds = (("likelihood", "context"), ("overlap", "context"), ("overlap", "rotated"))
    for domain, name in bounds:
        low = metrics[domain]["paired"][name]["both"]["low"]
        checks[f"{domain}.both.lower_ci_vs_{name}"] = low > 0
    branch, context = arms["branch"], arms["context"]
    for metric, numerator, denominator in (
        ("empty_or_capped", "empty_or_capped_count", "replies"),
        ("trigram_repetition", "repeated_trigrams", "trigrams"),
    ):
        gain = Fraction(branch[numerator], max(1, branch[denominator])) - Fraction(
            context[numerator], max(1, context[denominator])
        )
        limit = CHECKS[f"max_increase_{metric}_vs_frozen_context"]
        checks[f"{metric}_vs_context"] = gain <= Fraction(str(limit))
    return {"passed": all(checks.values()), "checks": checks}


def evaluate(likelihood, generated, targets, components, stops, decode, plan):
    _registration(plan)
    lengths, generation = _validate(likelihood, generated, targets, components, stops, decode)
    references = [
        [prior._text(row[:n].tolist(), decode) for row, n in zip(rows, sizes, strict=True)]
        for rows, sizes in zip(targets, lengths, strict=True)
    ]
    if any(not all(row) or len(set(row)) != 4 for row in references):
        raise ValueError("Expected four distinct nonblank decoded references per query")
    overlap, arms = {}, {}
    for name in ARMS:
        sizes, stopped = generation[name]
        overlap[name], arms[name] = prior._greedy(generated[name], sizes, stopped, references, decode)
        arms[name].update(
            mean_generated_length=float(sizes.mean()),
            mean_generated_length_with_stop=float((sizes + stopped).mean()),
            zero_content_count=int((sizes == 0).sum()),
            stopped_count=int(stopped.sum()),
            capped_count=int((~stopped).sum()),
        )
    metrics = _summarize(likelihood, overlap, components, UNCERTAINTY["draws"], UNCERTAINTY["seed"])
    return {
        "metrics": metrics,
        "diagnostics": {
            "arms": arms,
            "length_unit": "content_tokens_excluding_stop_and_padding",
            "mean_reference_length": float(lengths.mean()),
            "mean_reference_length_with_stop": float((lengths + 1).mean()),
            "quality_not_rated": True,
        },
        "gate": _gate(metrics, arms),
        "promote": False,
    }
