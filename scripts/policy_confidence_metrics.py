from collections import Counter, defaultdict
from dataclasses import dataclass
from math import comb, isfinite
from random import Random
from statistics import fmean

from scripts.policy_confidence_panel import normalize, tokens

GATES = ("first", "minimum", "length", "agreement")


@dataclass(frozen=True)
class Proposal:
    key: str
    answer: str
    status: str
    first: float
    minimum: float
    agreement: float

    def __post_init__(self):
        if self.status not in ("answer", "abstention", "failure"):
            raise ValueError("Unexpected response state")
        if self.status != "failure" and (
            not self.answer.strip()
            or not 0 <= self.first <= 1
            or not isfinite(self.minimum)
            or self.minimum > 0
            or not -2 <= self.agreement <= 0
        ):
            raise ValueError("Missing or invalid response signal")

    def score(self, measure):
        if measure == "length":
            return -len(tokens(self.answer))
        if measure not in GATES:
            raise KeyError(measure)
        return getattr(self, measure)

    def keep(self, measure, threshold):
        return self.status == "answer" and (
            threshold is None or self.score(measure) >= threshold
        )


def proposal(row, abstention):
    if row["status"] != "ok":
        return Proposal(row["key"], "", "failure", 0.0, 0.0, -2.0)
    status = "abstention" if normalize(row["answer"]) == normalize(abstention) else "answer"
    agreement = -2.0 if row["disagreement"] is None else -row["disagreement"]
    return Proposal(row["key"], row["answer"], status, row["first"], row["minimum"], agreement)


@dataclass(frozen=True)
class Scored:
    item: Proposal
    exact: bool

    def utility(self, accepted, penalty=1):
        if self.item.status == "failure":
            return -penalty
        if not accepted:
            return 0
        return 1 if self.exact else -penalty


def evaluate(items, references):
    if len(items) != len(references) or {p.key for p in items} != references.keys():
        raise ValueError("Incomplete or repeated reference join")
    scored = []
    for item in items:
        wanted = normalize(references[item.key])
        hit = item.status == "answer" and bool(wanted) and normalize(item.answer) == wanted
        scored.append(Scored(item, hit))
    return scored


def calibrate(dev):
    correct = [r.item for r in dev if r.exact]
    keep = (len(correct) * 85 + 99) // 100
    return {
        "n": len(dev),
        "exact": len(correct),
        "keep_at_least": keep,
        "thresholds": {
            name: sorted((p.score(name) for p in correct), reverse=True)[keep - 1] if keep else None
            for name in GATES
        },
    }


def decisions(items, measure=None, threshold=None):
    result = {item.key: item.keep(measure, threshold) for item in items}
    if len(result) != len(items):
        raise ValueError("Repeated recording")
    return result


def ratio(a, b):
    return a / b if b else None


def counts(rows, accepted):
    if len(rows) != len(accepted) or {r.item.key for r in rows} != accepted.keys():
        raise ValueError("Incomplete answer decisions")
    right = wrong = failures = abstained = rejected = 0
    for row in rows:
        keep = accepted[row.item.key]
        if type(keep) is not bool or (keep and row.item.status != "answer"):
            raise ValueError("Invalid acceptance mask")
        if row.item.status == "failure":
            failures += 1
        elif row.item.status == "abstention":
            abstained += 1
        elif not keep:
            rejected += 1
        elif row.exact:
            right += 1
        else:
            wrong += 1
    n = len(rows)
    return {
        "n": n,
        "answered": right + wrong,
        "correct": right,
        "nonmatching": wrong,
        "failure": failures,
        "explicit_abstention": abstained,
        "rejected": rejected,
        "coverage": ratio(right + wrong, n),
        "selective_risk": ratio(wrong, right + wrong),
        "retained": ratio(right, sum(r.exact for r in rows)),
        "utility": ratio(right - wrong - failures, n),
        "utility_2": ratio(right - 2 * (wrong + failures), n),
    }


def random_control(raw, gated):
    if raw["n"] != gated["n"] or raw["answered"] < gated["answered"]:
        raise ValueError("Coverage mismatch")
    p = gated["answered"] / raw["answered"] if raw["answered"] else 0.0
    c = raw["correct"] * p
    w = raw["nonmatching"] * p
    return {
        "n": raw["n"],
        "answered": gated["answered"],
        "expected_correct": c,
        "expected_nonmatching": w,
        "expected_utility": ratio(c - w - raw["failure"], raw["n"]),
        "expected_utility_2": ratio(c - 2 * (w + raw["failure"]), raw["n"]),
    }


def ranking(rows, name):
    groups = defaultdict(Counter)
    for row in rows:
        if row.item.status == "answer":
            groups[row.item.score(name)][row.exact] += 1
    correct = wrong = twice_area = 0
    risk_sum = 0.0
    curve = []
    for _, group in sorted(groups.items(), reverse=True):
        twice_area += (2 * correct + group[True]) * group[False]
        correct += group[True]
        wrong += group[False]
        risk_sum += group.total() * wrong / (correct + wrong)
        curve.append([correct + wrong, wrong])
    return {
        "attempted": correct + wrong,
        "correct": correct,
        "auroc": ratio(twice_area, 2 * correct * wrong),
        "risk_curve_accepted_wrong": curve,
        "area_over_attempted_tie_blocks": ratio(risk_sum, correct + wrong),
    }


def interval(differences, plan):
    if not differences:
        raise ValueError("No paired questions")
    rng = Random(plan["seed"])
    draws = plan["draws"]
    means = sorted(fmean(rng.choices(differences, k=len(differences))) for _ in range(draws))
    return [means[int(draws * 0.025)], means[int(draws * 0.975)]]


def sign_flip(changes):
    if not set(changes) <= {-1, 0, 1}:
        raise ValueError("Expected unit paired utility changes")
    pos, neg = changes.count(1), changes.count(-1)
    n = pos + neg
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / (2**n))


def paired(rows, choices, plan):
    changes = [
        r.utility(choices[r.item.key]) - r.utility(r.item.status == "answer")
        for r in rows
    ]
    return {
        "n": len(changes),
        "correct_dropped": changes.count(-1),
        "nonmatches_dropped": changes.count(1),
        "delta": fmean(changes),
        "delta_2": (2 * changes.count(1) - changes.count(-1)) / len(rows),
        "ci95": interval(changes, plan),
        "sign_flip_p": sign_flip(changes),
    }


def matched(rows, choices, questions, rules, plan):
    by_question = defaultdict(list)
    for row in rows:
        by_question[questions[row.item.key]].append(row)
    if (
        len(by_question) != rules["test_cross_region_questions"]
        or any(len(rr) != len(rules["regions"]) for rr in by_question.values())
    ):
        raise ValueError("Incomplete matched regions")
    changes = []
    all_kept = same_answer = all_correct = 0
    for rr in by_question.values():
        accepted = [r for r in rr if choices[r.item.key]]
        if len(accepted) == len(rr):
            all_kept += 1
            all_correct += all(r.exact for r in accepted)
            same_answer += len({normalize(r.item.answer) for r in accepted}) == 1
        changes.append(fmean(
            r.utility(choices[r.item.key]) - r.utility(r.item.status == "answer")
            for r in rr
        ))
    return {
        "questions": len(by_question),
        "all_accepted": all_kept,
        "all_correct": all_correct,
        "same_answer_all_accepted": same_answer,
        "delta": fmean(changes),
        "ci95_question_cluster": interval(changes, plan),
        "counts": counts(rows, choices),
    }


def anchor_comparison(literal, factual, accepted):
    def outcome(row, keep):
        if row.item.status != "answer":
            return row.item.status
        if not keep:
            return "withheld"
        return "correct" if row.exact else "nonmatch"

    original = {r.item.key: r for r in literal}
    transitions = Counter()
    utility = utility_2 = gained = lost = 0
    for row in factual:
        anchor = original[row.item.key]
        keep = accepted[row.item.key]
        before = outcome(anchor, True)
        after = outcome(row, keep)
        transitions[before + "_to_" + after] += 1
        answered = anchor.item.status == "answer"
        utility += row.utility(keep) - anchor.utility(answered)
        utility_2 += row.utility(keep, 2) - anchor.utility(answered, 2)
        gained += after == "correct" and before != "correct"
        lost += after != "correct" and before == "correct"
    return {
        "transitions": dict(transitions),
        "correct_gained": gained,
        "correct_lost": lost,
        "delta": ratio(utility, len(factual)),
        "delta_2": ratio(utility_2, len(factual)),
    }


def primary(literal, factual, calibration, plan):
    if {r.item.key for r in literal} != {r.item.key for r in factual}:
        raise ValueError("Missing paired arm")
    items = [r.item for r in factual]
    masks = {
        name: decisions(items, name, calibration["thresholds"][name])
        for name in GATES
    }
    ungated = counts(factual, decisions(items))
    by_gate = {k: counts(factual, v) for k, v in masks.items()}
    paired_result = paired(factual, masks["first"], plan)
    retention = by_gate["first"]["retained"]
    return {
        "literal": counts(literal, decisions([r.item for r in literal])),
        "ungated": ungated,
        "gates": by_gate,
        "literal_to_factual": anchor_comparison(literal, factual, decisions(items)),
        "literal_to_gate": anchor_comparison(literal, factual, masks["first"]),
        "matched_uniform": random_control(ungated, by_gate["first"]),
        "ranking": {name: ranking(factual, name) for name in GATES},
        "paired": paired_result,
        "criterion_met": (
            paired_result["delta"] > 0 and retention >= 0.85
            if calibration["exact"] and retention is not None else None
        ),
    }
