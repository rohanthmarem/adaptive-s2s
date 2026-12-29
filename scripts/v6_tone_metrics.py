from fractions import Fraction
from itertools import combinations

import numpy as np

from scripts import v6_quartet_contrasts as quartet
from scripts.v6_translate_metrics import chrf

ARMS = ("context", "static", "shuffled", "diagonal", "zero")
VOCAB = 248320
LEFT, RIGHT = np.triu_indices(4, 1)
PRIMARY = ["likelihood.both", "overlap.both"]
GATE = {
    "minimum_gain_over_shuffled": 0.05,
    "lower_ci_vs": ["shuffled", "zero", "permuted"],
    "positive_vs": ["static"],
    "report_only": ["diagonal"],
    "max_increase_empty_or_capped_vs_zero": 0.05,
    "maximum_repetition_increase_vs_zero": 0.05,
    "diagonal_logp_nondecreasing_vs_zero": True,
    "strict": True,
}
DEFINITIONS = {
    "likelihood": "Per-target mean token log p including stop",
    "total_logp": "Same quartet metrics on per-target sums including stop",
    "overlap": "100 times casefolded nonwhitespace character F2, zero for blank output",
    "clamped_tokens": "Positive token log probabilities clipped to zero across the crossed scores",
    "top1": "Fraction of rows where the intended answer beats all three others",
    "all4": "Fraction of queries with all four rows correct",
    "both": "Fraction of unordered pairs with both within-row preferences correct",
    "direction": "Fraction of pairs where the matched sum beats the swapped sum",
    "assignment": "Fraction of queries where the matched sum beats all 23 other assignments",
    "strict": "Each comparison must exceed the reported margin",
    "permuted": "Mean of the metrics from all nine row derangements of context",
    "first_fork_margin": "Mean Lii + Ljj - Lji - Lij at first unequal target ID including stop",
    "after_fork_margin": (
        "Same contrast of per-target means strictly after fork including stop, both tails required"
    ),
    "same_reply_pairs": "Fraction of within-query pairs with equal stripped decoded text",
    "distinct": "Mean unique stripped replies per query including blanks",
    "median_generated_length": "Median content ID count per reply excluding stop and padding",
    "empty": "Fraction of replies with no content IDs or blank decoded text",
    "stopped": "Fraction of replies ending in either stop, including at cap",
    "capped": "Fraction of replies filling the cap without a stop",
    "empty_or_capped": "Fraction of replies meeting either condition, counted once",
    "trigram_repetition": (
        "Repeated content ID triples within a reply divided by all triples, zero if none"
    ),
}


def _array(x, dtype, shape):
    if (
        not isinstance(x, np.ndarray)
        or np.ma.isMaskedArray(x)
        or x.dtype.type is not dtype
        or x.shape != shape
    ):
        raise ValueError(f"Expected an unmasked {dtype.__name__} array of shape {shape}")


def _lengths(ids, stops):
    pad = ids == -1
    stop = (ids == stops[0]) | (ids == stops[1])
    terminal = pad | stop
    if (
        ids.min() < -1
        or ids.max() >= VOCAB
        or pad[..., 0].any()
        or not np.array_equal(pad[..., 1:], terminal[..., :-1])
    ):
        raise ValueError("Expected in-vocabulary IDs, padding only after stop, or a full cap")
    return (~terminal).sum(axis=-1), stop.any(axis=-1)


def _validate(token_logp, generated, targets, components, stops, decode, evaluation):
    if (
        not isinstance(evaluation, dict)
        or not {"draws", "seed"} <= evaluation.keys()
        or evaluation.get("margin") != quartet.MARGIN
        or evaluation.get("primary") != PRIMARY
        or evaluation.get("controls") != ["static", "shuffled", "zero", "permuted", "diagonal"]
        or evaluation.get("gate") != GATE
        or evaluation.get("promote") is not False
    ):
        raise ValueError("Expected the registered four-condition evaluation")
    if (
        not callable(decode)
        or not isinstance(stops, list)
        or len(stops) != 2
        or any(type(s) is not int or not 0 <= s < VOCAB for s in stops)
        or stops[0] == stops[1]
    ):
        raise ValueError("Expected a decoder and two distinct stop IDs")
    if not isinstance(targets, np.ndarray) or targets.ndim != 3:
        raise ValueError("Expected a rank-three target tensor")
    queries, _, cap = targets.shape
    _array(targets, np.int64, (queries, 4, cap))
    _array(components, np.int64, (queries,))
    if cap < 2 or (components < 0).any() or np.unique(components).size < 2:
        raise ValueError("Need at least two components and space for content plus stop")

    lengths, _ = _lengths(targets, stops)
    differs = targets[:, LEFT] != targets[:, RIGHT]
    if (
        not (lengths > 0).all()
        or not (targets == stops[0]).any(axis=-1).all()
        or not differs.any(axis=-1).all()
    ):
        raise ValueError("Expected four distinct nonempty targets ending in the first stop")
    for group in (token_logp, generated):
        if not isinstance(group, dict) or group.keys() != set(ARMS):
            raise ValueError("Expected the five registered arms")
    generation = {}
    for arm in ARMS:
        x, ids = token_logp[arm], generated[arm]
        _array(x, np.float32, (queries, 4, 4, cap))
        _array(ids, np.int64, targets.shape)
        if (
            not np.isfinite(x).all()
            or x.max() > 1e-5
            or ((x != 0) & (targets[:, None] == -1)).any()
        ):
            raise ValueError("Expected finite log probabilities with exact zero padding")
        if arm == "zero" and ((x != x[:, :1]).any() or (ids != ids[:, :1]).any()):
            raise ValueError("Bypass predictions must agree across conditions")
        generation[arm] = _lengths(ids, stops)
    return lengths, differs.argmax(axis=-1), generation


def _fork_margins(scores, lengths, fork):
    tail = np.arange(scores.shape[-1]) > fork[..., None]

    def contrasts(i, j):
        gap = np.subtract(scores[:, i, i], scores[:, j, i], dtype=np.float64)
        first = np.take_along_axis(gap, fork[..., None], axis=-1)[..., 0]
        return first, gap.sum(axis=-1, where=tail), lengths[:, i] - fork - 1

    left, a, n = contrasts(LEFT, RIGHT)
    right, b, m = contrasts(RIGHT, LEFT)
    valid = (n > 0) & (m > 0)
    after = a[valid] / n[valid] + b[valid] / m[valid]
    return {
        "first_fork_margin": float((left + right).mean()),
        "first_fork_pairs": int(fork.size),
        "after_fork_margin": float(after.mean()) if after.size else None,
        "after_fork_pairs": int(after.size),
    }


def _text(ids, decode):
    value = decode(ids) if ids else ""
    if not isinstance(value, str):
        raise ValueError("Decoder must return text")
    return value.strip()


def _greedy(ids, lengths, stopped, references, decode):
    overlap = np.zeros((len(ids), 4, 4))
    empty = np.zeros_like(stopped)
    same = distinct = triples = repeats = 0
    for q, rows in enumerate(ids):
        replies = []
        for i, row in enumerate(rows):
            tokens = row[: lengths[q, i]].tolist()
            count = max(0, len(tokens) - 2)
            triples += count
            repeats += count - len(set(zip(tokens, tokens[1:], tokens[2:])))
            reply = _text(tokens, decode)
            replies.append(reply)
            empty[q, i] = not reply
            if reply:
                overlap[q, i] = [100 * chrf(reply, ref) for ref in references[q]]
        same += sum(a == b for a, b in combinations(replies, 2))
        distinct += len(set(replies))
    errors = empty | ~stopped
    return overlap, {
        "replies": int(lengths.size),
        "same_reply_pairs": same / (6 * len(ids)),
        "distinct": distinct / len(ids),
        "median_generated_length": float(np.median(lengths)),
        "empty": float(empty.mean()),
        "stopped": float(stopped.mean()),
        "capped": float((~stopped).mean()),
        "empty_or_capped": float(errors.mean()),
        "empty_or_capped_count": int(errors.sum()),
        "trigrams": triples,
        "repeated_trigrams": repeats,
        "trigram_repetition": repeats / max(1, triples),
    }


def _gate(metrics, arms, evaluation):
    rule = evaluation["gate"]
    checks = {}
    pairs = 6 * metrics["queries"]
    for primary in evaluation["primary"]:
        domain, metric = primary.split(".")
        paired = metrics[domain]["paired"]
        gain = round(paired["shuffled"][metric]["delta"] * pairs) / pairs
        checks[primary + ".gain_over_shuffled"] = gain >= rule["minimum_gain_over_shuffled"]
        for control in rule["lower_ci_vs"]:
            checks[primary + ".lower_ci_vs_" + control] = paired[control][metric]["low"] > 0
        for control in rule["positive_vs"]:
            pair_gain = round(paired[control][metric]["delta"] * pairs)
            checks[primary + ".positive_vs_" + control] = pair_gain > 0
    diagonal = metrics["likelihood"]["paired"]["zero"]["diagonal"]["delta"]
    checks["diagonal_logp_nondecreasing_vs_zero"] = diagonal >= 0
    context, zero = arms["context"], arms["zero"]
    errors = context["empty_or_capped_count"] - zero["empty_or_capped_count"]
    checks["empty_or_capped_vs_zero"] = (
        errors / context["replies"] <= rule["max_increase_empty_or_capped_vs_zero"]
    )

    def rate(row):
        return Fraction(row["repeated_trigrams"], max(1, row["trigrams"]))

    increase = rate(context) - rate(zero)
    checks["trigram_repetition_vs_zero"] = (
        float(increase) <= rule["maximum_repetition_increase_vs_zero"]
    )
    return {"passed": all(checks.values()), "checks": checks}


def evaluate(token_logp, generated, targets, components, stops, decode, evaluation):
    lengths, fork, generation = _validate(
        token_logp, generated, targets, components, stops, decode, evaluation
    )
    references = [
        [_text(row[:n].tolist(), decode) for row, n in zip(rows, sizes, strict=True)]
        for rows, sizes in zip(targets, lengths, strict=True)
    ]
    sizes = lengths + 1
    totals, likelihood, overlap, arms = {}, {}, {}, {}
    for arm in ARMS:
        scores = np.minimum(token_logp[arm], np.float32(0))
        totals[arm] = scores.sum(axis=-1, dtype=np.float64)
        likelihood[arm] = totals[arm] / sizes[:, None]
        overlap[arm], arms[arm] = _greedy(generated[arm], *generation[arm], references, decode)
        arms[arm]["clamped_tokens"] = int(np.count_nonzero(token_logp[arm] > 0))
        arms[arm].update(_fork_margins(scores, sizes, fork))

    metrics = quartet.summarize(
        likelihood, overlap, components, draws=evaluation["draws"], seed=evaluation["seed"]
    )
    raw = quartet._panel(totals, len(targets), "likelihood")
    return {
        "metrics": metrics,
        "diagnostics": {
            "definitions": dict(DEFINITIONS),
            "arms": arms,
            "total_logp": {
                name: {key: float(v.mean()) for key, v in row.items()}
                for name, row in raw.items()
            },
            "quality_not_rated": True,
        },
        "gate": _gate(metrics, arms, evaluation),
        "promote": False,
    }
