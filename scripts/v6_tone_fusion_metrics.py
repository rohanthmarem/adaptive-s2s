from fractions import Fraction

import numpy as np

from scripts import v6_tone_attention_metrics as p40


SLOTS = {"fusion": "context", "shifted": "shuffled", "p40": "shared"}
ARMS = tuple(SLOTS)
CONTROLS = ("p40", "shifted")
MIN_NET_WINS = 22
PRESERVATION_LIMIT = Fraction(1, 20)


def _slots(panel):
    if (
        not isinstance(panel, dict)
        or any(type(name) is not str for name in panel)
        or panel.keys() != SLOTS.keys()
    ):
        raise ValueError("Expected exactly fusion, shifted and p40")
    anchor = panel["p40"]
    if not isinstance(anchor, np.ndarray) or anchor.ndim not in (3, 4) or anchor.shape[1] != 4:
        raise ValueError("Expected four P40 cue rows per query")
    neutral = np.broadcast_to(anchor[:, :1], anchor.shape)
    slots = {slot: panel[name] for name, slot in SLOTS.items()}
    return {**slots, "final_only": neutral, "readout": neutral, "zero": neutral}


def _contrast(values):
    if "context_only" not in values:
        return values
    result = values.copy()
    result["fusion_only"] = result.pop("context_only")
    result["fusion_count"] = result.pop("context_count")
    result["net_wins"] = result["fusion_only"] - result["control_only"]
    return result


def _retain(panel):
    if panel is None:
        return None
    return {
        **panel,
        "arms": {name: panel["arms"][slot] for name, slot in SLOTS.items()},
        "paired": {
            name: {
                metric: _contrast(values)
                for metric, values in panel["paired"][SLOTS[name]].items()
            }
            for name in CONTROLS
        },
    }


def _denominators(metrics, diagnostics):
    queries, rows, pairs = metrics["queries"], metrics["rows"], metrics["pairs"]
    return {
        "both": pairs,
        "direction": pairs,
        "eligible_pairs": pairs,
        "same_reply_pairs": pairs,
        "assignment": queries,
        "all4": queries,
        "distinct": queries,
        "top1": rows,
        "diagonal": rows,
        "off_diagonal": rows * (len(metrics["labels"]) - 1),
        "replies": rows,
        "lexical_stop": rows,
        "trigram_repetition": {
            name: arm["trigrams"] for name, arm in diagnostics["arms"].items()
        },
    }


def _repetition(arm):
    return Fraction(arm["repeated_trigrams"], max(1, arm["trigrams"]))


def _gate(metrics, diagnostics):
    likelihood = metrics["likelihood"]
    available = likelihood is not None
    window = metrics["window"]["paired"]["p40"]["both"]
    lexical = diagnostics["paired"]["p40"]["lexical_stop"]
    arms = diagnostics["arms"]
    repetition = _repetition(arms["fusion"]) - _repetition(arms["p40"])
    checks = {
        "teacher_available": available,
        "teacher_net_wins_vs_p40": available
        and likelihood["paired"]["p40"]["both"]["net_wins"] >= MIN_NET_WINS,
        "window_both_vs_p40": window["net_wins"] >= 0,
        "lexical_stop_vs_p40": Fraction(lexical["net_wins"], lexical["total"])
        >= -PRESERVATION_LIMIT,
        "trigram_repetition_vs_p40": repetition <= PRESERVATION_LIMIT,
    }
    for control in CONTROLS:
        checks["teacher_lower_positive_vs_" + control] = (
            available and likelihood["paired"][control]["both"]["low"] > 0
        )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "teacher_min_net_wins_vs_p40": MIN_NET_WINS,
        "teacher_lower_95_positive_vs": list(CONTROLS),
        "preservation_point_checks_vs_p40": {
            "window_both_delta_min": 0,
            "lexical_stop_delta_min": -float(PRESERVATION_LIMIT),
            "trigram_repetition_delta_max": float(PRESERVATION_LIMIT),
        },
        "noninferiority_claim": False,
        "acoustic_or_human_quality_claim": False,
    }


def evaluate(token_logp, generated, targets, components, stops, decode, labels):
    result = p40.evaluate(
        _slots(token_logp), _slots(generated), targets, components, stops, decode, labels=labels
    )
    metrics = result["metrics"].copy()
    diagnostics = _retain(result["diagnostics"])
    for domain in ("likelihood", "overlap", "window"):
        metrics[domain] = _retain(metrics[domain])
    metrics.update(
        focus="fusion",
        primary="likelihood.both",
        estimand="likelihood.both_mean_per_reply_including_terminal",
        primary_available=metrics.pop("secondary_available"),
        paired_controls=list(CONTROLS),
        pointwise_percentiles=[0.025, 0.975],
        denominators=_denominators(metrics, diagnostics),
    )
    if "secondary_unavailable" in diagnostics:
        diagnostics["primary_unavailable"] = diagnostics.pop("secondary_unavailable")
    return {
        "metrics": metrics,
        "diagnostics": diagnostics,
        "gate": _gate(metrics, diagnostics),
        "promote": False,
    }
