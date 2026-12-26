from __future__ import annotations

import math
import re
import sys
import tempfile
from collections import defaultdict
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import fmean

from rapidfuzz.distance import Levenshtein

from spoken_reasoning import (
    BINS, CALIBRATION, FEATURES, KEEP, OUT, PLANNER, THRESHOLDS, cases, diagnostic_truth, first_panel,
    git_file, scalar,
)
from spoken_reasoning_numbers import FACT_WORDS, NUMBER_WORDS, compare_facts, lex, parse

from adaptive_s2s.textutil import tokens


@cache
def planner():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        for name in ("reasoning", "reasoning_quantity", "reasoning_clock"):
            path = Path(folder) / ("__init__.py" if name == "reasoning" else f"{name}.py")
            path.write_bytes(git_file(PLANNER, f"src/inkling_duplex/{name}.py"))
        spec = spec_from_file_location(f"_planner_{PLANNER}", Path(folder) / "__init__.py")
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module.plan_reasoning


def predict(text, *, uncertain=False):
    plan = planner()(text, uncertain=uncertain)
    if not plan:
        return dict(verdict="abstain", action=None, reply="", domain=None)
    match = re.match(r"(yes|no)\b", plan.direct_reply, flags=re.I)
    return dict(
        verdict=match[1].lower() if match else plan.action, action=plan.action,
        reply=plan.direct_reply, domain=plan.domain,
    )


def validate_baseline():
    for original in first_panel():
        got = predict(original["text"])
        if any(got[k] != original[k] for k in got):
            raise ValueError("Pinned planner and released first-panel responses disagree")
    for case in cases():
        if case.panel == "clocks":
            result = predict(case.literal)
            if result["verdict"] != case.expected or not correct_result(result["reply"], case.answer_slot):
                raise ValueError(f"Original clock failed for {case.key}")


def correct_result(reply, expected):
    facts = parse(reply)
    if not expected or len(facts.slots) != 1 or facts.signals not in ((), ("minus",)):
        return False
    slot = facts.slots[0]
    kind = slot.split(":")[0]
    canonical = {"hour": "min", "km": "m"}.get(kind, kind)
    if canonical != expected.split(":")[0]:
        return False
    return (-1 if facts.signals else 1) * scalar(slot) == scalar(expected)


def confidence(words):
    all_words, numbers, facts = [], [], []
    for word in words:
        prob = word["prob"]
        if not 0 <= prob <= 1:
            raise ValueError("Word probability outside [0, 1]")
        pieces = lex(word["text"])
        if not pieces:
            continue
        all_words.append(prob)
        numeric = any(t in NUMBER_WORDS or t[0].isdigit() or t[0] == "." for t in pieces)
        if numeric:
            numbers.append(prob)
        if numeric or any(t in FACT_WORDS or t == "$" for t in pieces):
            facts.append(prob)
    return dict(
        fact_min=min(facts, default=0.0), number_min=min(numbers, default=0.0),
        word_min=min(all_words, default=0.0), word_mean=fmean(all_words) if all_words else 0.0,
    )


def assess(prediction, case, strict):
    answered = prediction["action"] == "answer"
    expected = case.expected.removeprefix("clarify_or_")
    negative = expected == "abstain"
    polarity = answered and prediction["verdict"] == expected
    correct = polarity and correct_result(prediction["reply"], case.answer_slot)
    return prediction | dict(
        direct=answered, clarify=prediction["action"] == "clarify", abstain=prediction["action"] is None,
        wrong_polarity=answered and not negative and not polarity,
        wrong_value_only=polarity and not correct,
        false_answer=answered and negative, false_trigger=negative and prediction["action"] is not None,
        correct=correct, wrong=answered and not correct, strict_direct=correct and strict,
        unsafe=answered and not (correct and strict),
    )


@cache
def case_index():
    return {case.key: case for case in cases()}


@cache
def original_interventions():
    return {
        case.key: row["action"]
        for case, row in zip((c for c in cases() if c.panel == "first"), first_panel(), strict=True)
    }


def score(key, heard, *, condition, voice=None, words=()):
    case = case_index()[key]
    features = confidence(words)
    normal, deferred = predict(heard), predict(heard, uncertain=True)
    exact_source = condition == "written"
    reference = parse(case.spoken)
    hypothesis = parse(heard, clock24=exact_source and case.panel == "clocks")
    strict = compare_facts(reference, hypothesis)
    truth = diagnostic_truth(case, hypothesis)
    target = case.expected.removeprefix("clarify_or_")
    lexical = tokens(case.literal if exact_source else case.spoken)
    decision = case.expected != "abstain"
    return dict(
        key=key, panel=case.panel, family=case.family, pair=case.pair, expected=case.expected,
        condition=condition, voice=voice, heard=heard, slots=hypothesis.slots, heard_signals=hypothesis.signals,
        first_miss=case.panel == "first" and decision and original_interventions()[key] is None,
        decision=decision, repair=case.expected.startswith("clarify_or_"), **strict,
        flip=truth is not None and truth != target, undecidable=decision and truth is None,
        word_edits=Levenshtein.distance(lexical, tokens(heard)), word_n=len(lexical),
        normalized_edits=Levenshtein.distance(reference.words, hypothesis.words),
        normalized_n=len(reference.words), features=features,
        normal=assess(normal, case, strict["strict"]), deferred=assess(deferred, case, strict["strict"]),
    )


def ratio(x, n):
    return round(x / n, 6) if n else None


def threshold(rows, feature):
    if {r["voice"] for r in rows} != set(CALIBRATION) or any(r["panel"] != "calibration" for r in rows):
        raise ValueError("Threshold fitting requires only the two independent calibration voices and prompts")
    good = {voice: [r for r in rows if r["voice"] == voice and r["normal"]["strict_direct"]] for voice in CALIBRATION}
    if not all(good.values()):
        raise ValueError("Cannot establish minimum answer retention for each voice")
    candidates = []
    for cut in THRESHOLDS:
        if any(sum(r["features"][feature] >= cut for r in subset) < KEEP * len(subset) for subset in good.values()):
            continue
        withheld = [r for r in rows if r["normal"]["direct"] and r["features"][feature] < cut]
        candidates.append((sum(r["normal"]["unsafe"] for r in withheld), -len(withheld), -cut))
    return -max(candidates)[2]


def selected(row, feature, cut):
    return row["deferred" if row["features"][feature] < cut else "normal"]


def policy(rows, feature="fact_min", cut=0.0):
    predictions = [selected(row, feature, cut) for row in rows]
    base = [r["normal"] for r in rows]
    fields = (
        "direct", "correct", "strict_direct", "unsafe", "wrong", "wrong_polarity", "wrong_value_only",
        "false_answer", "false_trigger", "abstain", "clarify",
    )
    totals = {name: sum(p[name] for p in predictions) for name in fields}
    before = sum(p["direct"] for p in base)
    strict = sum(p["strict_direct"] for p in base)
    return totals | dict(
        n=len(rows), flagged=sum(r["features"][feature] < cut for r in rows),
        withheld=before - totals["direct"], retained=ratio(totals["strict_direct"], strict),
        direct_fraction=ratio(totals["direct"], len(rows)), risk=ratio(totals["wrong"], totals["direct"]),
        random_wrong=ratio(sum(p["wrong"] for p in base) * totals["direct"], before),
        random_unsafe=ratio(sum(p["unsafe"] for p in base) * totals["direct"], before),
    )


def policies(rows, cuts):
    return {
        "no_gate": policy(rows), "always_uncertain": policy(rows, cut=math.inf),
        "fact_min_0.90": policy(rows, cut=0.9),
        **{name: policy(rows, name, cuts[name]) for name in FEATURES},
    }


def auc(observations):
    groups = defaultdict(lambda: [0, 0])
    total_error = 0
    for value, error in observations:
        groups[value][int(error)] += 1
        total_error += int(error)
    seen_errors = total_ok = twice_wins = 0
    for confidence_value in sorted(groups):
        ok, errors = groups[confidence_value]
        twice_wins += ok * (2 * seen_errors + errors)
        seen_errors += errors
        total_ok += ok
    return ratio(twice_wins, 2 * total_error * total_ok)


def discrimination(rows):
    direct = [r for r in rows if r["normal"]["direct"]]
    return {
        feature: dict(
            strict_input=auc((r["features"][feature], not r["strict"]) for r in rows),
            unsafe_direct=auc((r["features"][feature], r["normal"]["unsafe"]) for r in direct),
            wrong_direct=auc((r["features"][feature], r["normal"]["wrong"]) for r in direct),
        )
        for feature in FEATURES
    }


def reliability(rows, feature):
    result = []
    for lo, hi in zip(BINS, BINS[1:]):
        items = [
            r for r in rows if lo <= r["features"][feature] < hi
            or (hi == 1 and r["features"][feature] == 1)
        ]
        direct = sum(r["normal"]["direct"] for r in items)
        wrong = sum(r["normal"]["wrong"] for r in items)
        bad = sum(not r["strict"] for r in items)
        result.append(dict(
            lo=lo, hi=hi, n=len(items), strict_errors=bad, direct=direct, wrong=wrong,
            unsafe=sum(r["normal"]["unsafe"] for r in items),
            input_error_rate=ratio(bad, len(items)), risk=ratio(wrong, direct),
        ))
    return result


def paired(rows, *, feature="fact_min", cut=0.0):
    pairs = defaultdict(list)
    for r in rows:
        if r["pair"] and not r["repair"]:
            pairs[(r["voice"], r["condition"], r["pair"])].append(r)
    both = [group for group in pairs.values() if len(group) == 2]
    if any({r["expected"] for r in group} != {"yes", "no"} for group in both):
        raise ValueError("Counterfactuals must carry opposite labels")
    return dict(
        pairs=len(both), unpaired=len(pairs) - len(both),
        collapsed=sum(a["slots"] == b["slots"] and a["heard_signals"] == b["heard_signals"] for a, b in both),
        both_strict=sum(a["strict"] and b["strict"] for a, b in both),
        both_direct=sum(all(selected(r, feature, cut)["direct"] for r in group) for group in both),
        both_correct=sum(all(selected(r, feature, cut)["strict_direct"] for r in group) for group in both),
    )


def summarize(rows):
    fields = ("decision", "repair", "ordered", "signals", "strict", "values", "swap", "flip", "undecidable")
    total = {name: sum(r[name] for r in rows) for name in fields}
    return total | paired(rows) | policy(rows) | dict(
        wer=ratio(sum(r["word_edits"] for r in rows), sum(r["word_n"] for r in rows)),
        normalized_wer=ratio(sum(r["normalized_edits"] for r in rows), sum(r["normalized_n"] for r in rows)),
        strict_rate=ratio(total["strict"], len(rows)),
        wrong_fraction=ratio(sum(r["normal"]["wrong"] for r in rows), len(rows)),
    )
