from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from scripts import policy_hvb_data as data
from scripts import policy_hvb_fit as fit


REFERENCE = data.PLAN["reference"]
CONFIG = data.PLAN["score"]
QUESTIONS = frozenset(REFERENCE["question"])
NEGATIVES = frozenset(REFERENCE["nonquestion"])
KNOWN = QUESTIONS | NEGATIVES | {REFERENCE["unknown"]}
EXCLUDED = {"terminal", "caller_continuation", "overlap", "simultaneous", "gap_or_inversion"}


@dataclass(frozen=True)
class Reference:
    status: str
    tags: frozenset[str] = frozenset()
    y: int | None = None

    @property
    def mixed(self):
        return bool(self.tags & QUESTIONS and self.tags & NEGATIVES)


def decode(rows):
    answers = []
    for code, labels in rows:
        if code in EXCLUDED and labels is None:
            answers.append(Reference(code))
            continue
        if code != "agent" or labels is not None and not isinstance(labels, list):
            raise ValueError("Invalid reference join")
        if not labels or all(x is None or x == "" for x in labels):
            answers.append(Reference("missing_acts"))
            continue
        if any(not isinstance(x, str) or not x.strip() for x in labels):
            answers.append(Reference("unrecognized_act_vocabulary"))
            continue
        tags = frozenset(re.sub(r"[\s-]+", "_", x.strip().casefold()) for x in labels)
        if tags - KNOWN:
            answers.append(Reference("unrecognized_act_vocabulary"))
        elif tags & QUESTIONS:
            answers.append(Reference("question", tags, 1))
        elif tags & NEGATIVES:
            answers.append(Reference("nonquestion", tags, 0))
        else:
            answers.append(Reference("other_only", tags))
    return answers


def support(items, refs):
    if len(items) != len(refs):
        raise ValueError("Incomplete annotation coverage")
    scored = [(q, r) for q, r in zip(items, refs, strict=True) if r.y is not None]
    counts = Counter(r.status for r in refs)
    classes = [sum(r.y == y for _, r in scored) for y in (0, 1)]
    callers = [len({q.caller for q, r in scored if r.y == y}) for y in (0, 1)]
    people = {"caller": {q.caller for q, _ in scored}, "agent": {q.agent for q, _ in scored}}
    metrics = {
        "scored": len(scored), "calls": len({q.issue for q, _ in scored}),
        "per_class": min(classes), "callers_per_class": min(callers),
        "people_per_role": min(len(x) for x in people.values()),
    }
    failures = [k for k, threshold in REFERENCE["support_each"].items() if metrics[k] < threshold]
    if counts["unrecognized_act_vocabulary"]:
        failures.append("unrecognized_act_vocabulary")
    return {
        "rows": len(items), "funnel": dict(counts), "scored": metrics["scored"], "calls": metrics["calls"],
        "agents": len(people["agent"]), "callers": len(people["caller"]),
        "both_roles": len(people["agent"] & people["caller"]),
        "by_class": {"nonquestion": classes[0], "question": classes[1]},
        "callers_by_class": {"nonquestion": callers[0], "question": callers[1]},
        "mixed": sum(r.mixed for r in refs), "multiple_questions": sum(len(r.tags & QUESTIONS) > 1 for r in refs),
        "with_other": sum("other" in r.tags for _, r in scored),
        "multilabel": sum(len(r.tags) > 1 for r in refs),
        "unique_tags": {tag: sum(tag in r.tags for r in refs) for tag in sorted(KNOWN)},
        "failures": failures,
    }


def ratio(num, den):
    return float(num / den) if den else None


def measure(items, y, p):
    if not len(items):
        return {
            "rows": 0, "calls": 0, "brier": None, "micro_brier": None, "logloss": None, "macro_f1": None,
            "balanced_accuracy": None, "accuracy": None, "mean_probability": None, "confusion": None,
        }
    w = fit.issue_weights(items)
    loss = (p - y) ** 2
    bounded = np.clip(p, 1e-12, 1 - 1e-12)
    logloss = -(y * np.log(bounded) + (1 - y) * np.log1p(-bounded))
    predicted, actual = p >= 0.5, y == 1
    tp, fp = int((predicted & actual).sum()), int((predicted & ~actual).sum())
    tn, fn = int((~predicted & ~actual).sum()), int((~predicted & actual).sum())
    both = (tp + fn) and (tn + fp)
    return {
        "rows": len(items), "calls": len({q.issue for q in items}),
        "brier": float(np.average(loss, weights=w)), "micro_brier": float(loss.mean()),
        "logloss": float(np.average(logloss, weights=w)), "mean_probability": float(np.average(p, weights=w)),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": (tp + tn) / len(items),
        "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if both else None,
        "macro_f1": tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn) if both else None,
    }


def multiplicities(draws, actors, groups):
    result = np.ones((len(draws), len(groups)), dtype=np.float64)
    if groups:
        indices = [sorted({actors[x] for x in row}) for row in groups]
        for j in range(max(map(len, indices))):
            valid = [i for i, ids in enumerate(indices) if len(ids) > j]
            result[:, valid] *= draws[:, [indices[i][j] for i in valid]]
    return result


def contrast(values, samples):
    valid = len(samples)
    low, high = (np.quantile(samples, [.025, .975]) if valid else (None, None))
    return {
        "gain": float(values.mean()) if len(values) else None,
        "lower95": float(low) if valid else None, "upper95": float(high) if valid else None,
        "valid": valid, "empty": CONFIG["bootstrap"] - valid,
        "positive": bool(valid >= CONFIG["minimum_valid"] and low > 0),
        "wins": int((values > 0).sum()), "ties": int((values == 0).sum()), "losses": int((values < 0).sum()),
    }


def paired(items, y, values, pairs, check):
    members = defaultdict(list)
    for i, q in enumerate(items):
        members[q.issue].append(i)
    differences = (values - y[:, None]) ** 2 - (values[:, [fit.ARMS.index("full")]] - y[:, None]) ** 2
    calls = []
    for group in members.values():
        actors = {(items[i].caller, items[i].agent) for i in group}
        if len(actors) != 1:
            raise ValueError("Ambiguous actors within one call")
        calls.append(next(iter(actors)))
    actors = {name: i for i, name in enumerate(sorted({k for call in calls for k in call}))}
    effects = np.asarray([differences[g].mean(axis=0) for g in members.values()]).reshape(-1, len(fit.ARMS))
    pair_actors = [(items[i].caller, items[i].agent, items[j].caller, items[j].agent) for i, j in pairs]
    pair_effects = np.array([differences[[i, j], fit.ARMS.index("swap")].mean() for i, j in pairs])
    call_samples, pair_samples = [], []
    if actors:
        rng = np.random.default_rng(CONFIG["seed"])
        n = len(actors)
        for start in range(0, CONFIG["bootstrap"], 256):
            check()
            draws = rng.multinomial(n, np.full(n, 1 / n), size=min(256, CONFIG["bootstrap"] - start))
            for groups, delta, destination in ((calls, effects, call_samples), (pair_actors, pair_effects, pair_samples)):
                if not groups:
                    continue
                weights = multiplicities(draws, actors, groups)
                sums = weights.sum(axis=1)
                ok = sums > 0
                sample = (weights[ok] / sums[ok, None]) @ delta
                destination.extend(sample)
    samples = np.asarray(call_samples).reshape(-1, len(fit.ARMS))
    comparisons = {arm: contrast(effects[:, j], samples[:, j]) for j, arm in enumerate(fit.ARMS) if arm != "full"}
    return comparisons, contrast(pair_effects, np.asarray(pair_samples))


def matched(items, y, values, pairs, assigned, swap):
    opposite = [(i, j) for i, j in pairs if y[i] != y[j]]
    support_counts = {
        "scored_pairs": len(pairs), "discordant_pairs": len(opposite),
        "distinct_callers_discordant": len({items[i].caller for i, _ in opposite}),
    }
    failures = [k for k, n in CONFIG["matched_support"].items() if support_counts[k] < n]
    arms = {}
    for k, name in enumerate(fit.ARMS):
        p = values[:, k]
        correct = (p >= 0.5) == y
        good = sum(bool(correct[i] and correct[j]) for i, j in opposite)
        directional = [(p[i] - p[j]) * (y[i] - y[j]) for i, j in opposite]
        concordant = sum(1 if v > 0 else .5 if v == 0 else 0 for v in directional)
        arms[name] = {
            "brier": ratio(sum((p[i] - y[i]) ** 2 + (p[j] - y[j]) ** 2 for i, j in pairs), 2 * len(pairs)),
            "both_correct": good, "both_correct_rate": ratio(good, len(opposite)),
            "concordance": ratio(concordant, len(opposite)), "order_ties": sum(bool(x == 0) for x in directional),
        }
    return {
        "assigned": assigned, "both_scored": len(pairs), "excluded": assigned - len(pairs),
        "discordant": len(opposite), "concordant": len(pairs) - len(opposite),
        "distinct_callers_discordant": support_counts["distinct_callers_discordant"],
        "mean_duration_difference_ms": ratio(sum(abs(items[i].duration - items[j].duration) for i, j in pairs), len(pairs)),
        "insufficient": failures, "arms": arms, "swap": swap,
    }


def strata(items, refs, y, values):
    groups = {tag: [] for tag in sorted(KNOWN)}
    groups.update({name: [] for name in (
        "single_tag", "question_mixed", "unmixed_without_other", "source_train", "source_test",
        "source_validation", "whole_available", "cropped", "question_check_or_repeat", "question_general_only",
    )})
    for i, (q, r) in enumerate(zip(items, refs, strict=True)):
        for name in r.tags:
            groups[name].append(i)
        groups["source_" + q.source].append(i)
        groups["whole_available" if q.duration <= 1280 else "cropped"].append(i)
        if len(r.tags) == 1:
            groups["single_tag"].append(i)
        if r.mixed:
            groups["question_mixed"].append(i)
        elif "other" not in r.tags:
            groups["unmixed_without_other"].append(i)
        if r.tags & {"question_check", "question_repeat"}:
            groups["question_check_or_repeat"].append(i)
        elif "question_general" in r.tags:
            groups["question_general_only"].append(i)
    result = {}
    for name, positions in groups.items():
        subset = [items[i] for i in positions]
        observed = y[positions]
        summary = support(subset, [refs[i] for i in positions])
        result[name] = {
            "rows": len(subset), "questions": int(observed.sum()), "calls": summary["calls"],
            "callers": summary["callers"], "agents": summary["agents"], "insufficient": summary["failures"],
            "arms": {arm: measure(subset, observed, values[positions, j]) for j, arm in enumerate(fit.ARMS)},
        }
    return result


def validate(items, predictions):
    if (predictions["tokens_sha256"] != data.key([q.token for q in items])
            or set(predictions["arms"]) != set(fit.ARMS)
            or [list(p) for p in fit.match(items)] != predictions["pairs"]
            or fit.permutation(items) != predictions["permutation"]):
        raise ValueError("Forecast design changed")
    values = np.array([predictions["arms"][arm] for arm in fit.ARMS], dtype=np.float64).T
    if (values.shape != (len(items), len(fit.ARMS)) or not np.isfinite(values).all()
            or values.min() < 0 or values.max() > 1):
        raise ValueError("Forecast outside unit interval")
    return values


def grade(items, refs, predictions, check):
    predictions_by_row = validate(items, predictions)
    summary = support(items, refs)
    if "unrecognized_act_vocabulary" in summary["failures"]:
        return {"blocked": ["unrecognized_act_vocabulary"], "support": summary, "promotion": False}
    scored = [i for i, r in enumerate(refs) if r.y is not None]
    lookup = {index: row for row, index in enumerate(scored)}
    assigned = predictions["pairs"]
    pairs = [(lookup[i], lookup[j]) for i, j in assigned if i in lookup and j in lookup]
    subset = [items[i] for i in scored]
    valid = [refs[i] for i in scored]
    truth = np.array([r.y for r in valid], dtype=np.int64)
    values = predictions_by_row[scored]
    comparisons, swap = paired(subset, truth, values, pairs, check)
    detail = matched(subset, truth, values, pairs, len(assigned), swap)
    high = (
        not summary["failures"] and not detail["insufficient"] and swap["positive"]
        and all(comparisons[name]["positive"] for name in CONFIG["controls"])
    )
    return {
        "support": summary, "unmatched_forecasts": len(items) - 2 * len(assigned),
        "forecast_rows": len(items), "arms": {arm: measure(subset, truth, values[:, j]) for j, arm in enumerate(fit.ARMS)},
        "comparisons": comparisons, "matched": detail, "strata": strata(subset, valid, truth, values),
        "high_bar": high, "promotion": False, "deployment": False,
    }
