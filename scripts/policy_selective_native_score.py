import argparse
from collections import Counter
from dataclasses import dataclass
from math import ceil, comb
from pathlib import Path
from random import Random

from scripts import policy_confidence_panel as panel
from scripts import policy_selective_native_data as data
from scripts import policy_selective_native_review as review

RESULT = data.ROOT / "results.json"
ARMS = ("A", "B", "C", "D")
SUBSTANTIVE = frozenset("CWwA")


@dataclass(frozen=True)
class Item:
    codes: dict[str, str]
    questions: dict[str, str]
    words: int
    whisper_errors: int
    google_errors: int
    same: bool

    def __post_init__(self):
        if set(self.codes) != set(ARMS) or not set(self.codes.values()) <= set("ACWwQSRINFX"):
            raise ValueError("Missing or invalid role")
        if set(self.questions) != {k for k in ARMS if self.codes[k] == "Q"}:
            raise ValueError("Missing clarification grade")
        if not set(self.questions.values()) <= set("TGUA"):
            raise ValueError("Invalid clarification grade")
        if self.words <= 0 or min(self.whisper_errors, self.google_errors) < 0:
            raise ValueError("Invalid reference count")


def edits(reference, attempt):
    distances = list(range(len(attempt) + 1))
    for i, token in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(attempt, 1):
            current.append(min(
                distances[j] + 1, current[-1] + 1, distances[j - 1] + (other != token)
            ))
        distances = current
    return distances[-1]


def to_items(cohort, references, grades, clarification):
    rows = []
    for key, (left, right) in cohort.items():
        words = panel.tokens(references[key][0])
        a, b = panel.tokens(left), panel.tokens(right)
        rows.append(Item(
            {arm: grades[key, arm] for arm in ARMS},
            {arm: clarification[key, arm] for arm in ARMS if (key, arm) in clarification},
            len(words), edits(words, a), edits(words, b), a == b,
        ))
    return rows


def ratio(a, b):
    return a / b if b else None


def fidelity(rows):
    words = sum(r.words for r in rows)
    result = {"reference_words": words}
    for name in ("whisper", "google"):
        errors = [getattr(r, name + "_errors") for r in rows]
        result[name] = {
            "edits": sum(errors), "exact": errors.count(0),
            "corpus_wer": ratio(sum(errors), words),
            "mean_utterance_wer": ratio(sum(e / r.words for e, r in zip(errors, rows, strict=True)), len(rows)),
        }
    return result


def counts(rows, arm):
    totals = Counter(r.codes[arm] for r in rows)
    clarification = Counter(r.questions[arm] for r in rows if arm in r.questions)
    n = len(rows)
    answered = sum(totals[c] for c in SUBSTANTIVE)
    return {
        "n": n, "codes": dict(totals), "clarifications": dict(clarification),
        "decoded": n - totals["F"], "reviewable": n - totals["F"] - totals["X"],
        "substantive": answered, "coverage": ratio(answered, n),
        "correct_all": ratio(totals["C"], n), "wrong_all": ratio(totals["W"], n),
        "wrong_answered": ratio(totals["W"], answered), "correct_answered": ratio(totals["C"], answered),
        "qualified_or_unqualified_wrong_all": ratio(totals["W"] + totals["w"], n),
        "targeted_all": ratio(clarification["T"], n), "unnecessary_all": ratio(clarification["U"], n),
    }


def sign_test(gains, losses):
    n = gains + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)


def interval(values):
    sample = sorted(x for x in values if x is not None)
    return {
        "valid": len(sample),
        "bounds": [sample[ceil(q * len(sample)) - 1] for q in (.025, .975)] if sample else None,
    }


def bootstrap(pairs, config):
    random = Random(config["seed"])
    correct, wrong, retention = [], [], []
    for _ in range(config["draws"]):
        sample = random.choices(pairs, k=len(pairs))
        candidate = Counter(a for a, _ in sample)
        baseline = Counter(b for _, b in sample)
        correct.append((candidate["C"] - baseline["C"]) / len(pairs))
        wrong.append((candidate["W"] - baseline["W"]) / len(pairs))
        retention.append(ratio(sample.count(("C", "C")), baseline["C"]))
    return {
        "correct_delta_all": interval(correct),
        "wrong_delta_all": interval(wrong),
        "retention": interval(retention),
    }


def compare(rows, candidate, baseline, config=None):
    pairs = [(r.codes[candidate], r.codes[baseline]) for r in rows]
    transitions = Counter(b + a for a, b in pairs)
    n_correct = sum(b == "C" for _, b in pairs)
    result = {
        "n": len(rows), "transitions_baseline_first": dict(transitions),
        "joint_correct": transitions["CC"], "baseline_correct": n_correct,
        "correct_retained": ratio(transitions["CC"], n_correct),
    }
    for code in ("C", "W"):
        gains = sum(a == code and b != code for a, b in pairs)
        losses = sum(a != code and b == code for a, b in pairs)
        result[code] = {
            "gained": gains, "lost": losses, "delta": gains - losses,
            "rate_delta_all": ratio(gains - losses, len(rows)),
            "unadjusted_sign_p": sign_test(gains, losses),
        }
    reviewed = [r for r, (a, b) in zip(rows, pairs, strict=True) if not {a, b} & {"F", "X"}]
    if len(reviewed) != len(rows):
        result["both_reviewed"] = compare(reviewed, candidate, baseline)
    if config and rows:
        result["bootstrap"] = bootstrap(pairs, config)
    return result


def criteria(rows):
    comparison = compare(rows, "C", "B")
    valid = all(r.codes[k] not in {"F", "X"} for r in rows for k in ("C", "B"))
    n_correct = comparison["baseline_correct"]
    if not valid or not n_correct:
        return "inconclusive"
    ok = (
        comparison["joint_correct"] * 100 >= n_correct * 85
        and comparison["C"]["delta"] >= 0 and comparison["W"]["delta"] < 0
    )
    return "met" if ok else "missed"


def summarize(rows, plan, *, draw=False):
    comparisons = [plan["primary"], *plan["secondary"]]
    support = Counter()
    unreviewed = 0
    for row in rows:
        if any(row.codes[k] in {"F", "X"} for k in ("A", "C", "D")):
            unreviewed += 1
            continue
        pattern = "".join(k for k in ("A", "D") if row.codes[k] == "C") or "neither"
        support[pattern, row.codes["C"] == "C"] += 1
    return {
        "n": len(rows),
        "transcripts": fidelity(rows),
        "arms": {arm: counts(rows, arm) for arm in ARMS},
        "paired": {
            a + "_vs_" + b: compare(rows, a, b, plan if draw else None) for a, b in comparisons
        },
        "unreviewed_A_C_D": unreviewed,
        "correct_single_inputs": {
            k: {"C_correct": support[k, True], "C_not_correct": support[k, False]}
            for k in ("A", "D", "AD", "neither")
        },
    }


def evaluate():
    inputs = review.context()
    cohort, _, references = inputs
    codes = review.unblind(review.PRIMARY, inputs)
    clarifications = review.unblind(review.FOLLOWUP, inputs)
    rows = to_items(cohort, references, codes, clarifications)
    plan = data.spec()["analysis"]
    if len(rows) != data.spec()["selection"]["n"]:
        raise ValueError("Incomplete panel")
    group = {
        "normalized_identical": [r for r in rows if r.same],
        "normalized_different": [r for r in rows if not r.same],
        "whisper_fewer_edits": [r for r in rows if r.whisper_errors < r.google_errors],
        "google_fewer_edits": [r for r in rows if r.whisper_errors > r.google_errors],
        "equal_edits": [r for r in rows if r.whisper_errors == r.google_errors],
    }
    values = Counter(data.normalize(q) for q, _ in references.values())
    return {
        "protocol": panel.fingerprint(data.DESIGN),
        "implementation": panel.fingerprint(Path(__file__)),
        "predictions": panel.fingerprint(data.PREDICTIONS),
        "review": panel.fingerprint(review.grades(review.FOLLOWUP)),
        "normalized_official_duplicates": sum(n for n in values.values() if n > 1),
        "primary": criteria(rows),
        "all": summarize(rows, plan, draw=True),
        "strata": {name: summarize(part, plan) for name, part in group.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["score", "verify"])
    args = parser.parse_args()
    data.local()
    results = evaluate()
    if args.action == "score":
        panel.freeze(RESULT, results)
    if panel.read(RESULT) != results:
        raise ValueError("Results changed")
    print(results["primary"], panel.fingerprint(RESULT))
    print(panel.packed(results["all"]))
