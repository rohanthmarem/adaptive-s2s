import json
from collections import Counter
from itertools import combinations
from statistics import fmean

from scripts.stress_understanding import WordNet, compare, interpret, tokens
from scripts.stress_understanding_eval import (
    align,
    interval,
    predictions,
    rounded,
)
from scripts.stress_understanding_lm import BASELINE_SHA, EXPERIMENTS, MEASURED
from scripts.stress_understanding_source import (
    WORK,
    atomic,
    checked,
    counterparts,
    resource,
    sha,
    stress_test,
)


def exact_swap(group_points):
    total = sum(group_points)
    ways = Counter({0: 1})
    for d in group_points:
        updated = Counter()
        for k, c in ways.items():
            updated[k + d] += c
            updated[k - d] += c
        ways = updated
    return sum(c for k, c in ways.items() if abs(k) >= abs(total)) / sum(ways.values())


def credit(first, reverse, label):
    if first is None and reverse is None:
        return 0.5
    if first == reverse or first is None or reverse is None:
        raise ValueError("Asymmetric decision")
    return int(first == label and reverse != label)


def independent(q, item, db):
    options = (q.options, q.options[::-1])
    result = []
    for answers in options:
        view = compare(item.words, answers, db)
        choice = interpret(item.words, item.codes, answers, db)
        gated = interpret(item.words, item.codes, answers, db, gap=206)
        scores = []
        for group in combinations(item.eligible, len(item.focus)):
            in_set = [x for i, x in enumerate(view.differences) if i in group]
            other = [x for i, x in enumerate(view.differences) if i not in group]
            contrast = sum(in_set) * len(other) - sum(other) * len(in_set)
            scores.append(None if contrast == 0 else int(contrast < 0))
        result.append((choice, gated, view.choose(()), scores))
    a, b = result
    matches, cost, _ = align(item.words, q.text.split())
    localized = sum(matches.get(k) in q.positions for k in item.focus)
    return {
        "cue": credit(a[0], b[0], q.label),
        "admitted": a[1] is not None,
        "gated": int(a[1] == q.label and b[1] == 1 - q.label),
        "no_cue": credit(a[2], b[2], q.label),
        "shuffled": fmean(credit(x, y, q.label) for x, y in zip(a[3], b[3], strict=True)),
        "localized": localized / len(item.focus) if item.focus else 0,
        "exact": cost == 0,
        "single": len(q.positions) == 1,
    }


def summarize(questions, rows, pairs, *, exchangeable=False):
    ids = {k for pair in pairs for k in pair}
    cases = [q for q in questions if q.id in ids]
    source = {key: {k: rows[k][key] for k in ids} for key in ("cue", "no_cue", "shuffled")}
    stats = {
        "pairs": len(pairs),
        "solved": sum(rows[k]["cue"] == rows[v]["cue"] == 1 for k, v in pairs),
        "accuracy": {key: fmean(values.values()) for key, values in source.items()},
        "gain": interval(cases, source["cue"], source["no_cue"]),
    }
    if exchangeable:
        delta = [round(2 * (rows[k]["cue"] + rows[v]["cue"] - 1)) for k, v in pairs]
        if not all(rows[k]["no_cue"] + rows[v]["no_cue"] == 1 for k, v in pairs):
            raise ValueError("Text-only gain on identical controls")
        stats["within_pair_two_sided_exact_p"] = exact_swap(delta)
    return stats


def audit():
    original = json.loads(checked(EXPERIMENTS / "stress_readout.json", BASELINE_SHA))
    db = WordNet(resource("english-wordnet-2025.zip"))
    questions = stress_test()
    cp = counterparts(questions)
    pairs = [(k, v) for k, v in cp.items() if k < v]
    output = {"source": BASELINE_SHA, "kind": "post_readout_checks"}
    per_view = {}
    for name in MEASURED:
        reference = original[name]
        source = checked(WORK / (name + ".jsonl"), reference["sha256"])
        inputs = predictions(source, questions)
        rows = {q.id: independent(q, inputs[q.id], db) for q in questions}
        per_view[name] = rows
        full = summarize(questions, rows, pairs)
        checks = reference["observed"]["contrast"]
        for key, value in full["accuracy"].items():
            if round(value, 6) != checks[key]["paired_accuracy"]:
                raise ValueError("Different paired accuracy")
        for key in ("cue", "no_cue", "shuffled"):
            if round(fmean(r[key] for r in rows.values()), 6) != checks[key]["accuracy"]:
                raise ValueError("Different inclusive accuracy")
        selective = reference["observed"]["selective"]
        if (
            sum(r["admitted"] for r in rows.values()) != selective["answered"]
            or sum(r["gated"] for r in rows.values()) != selective["correct"]
        ):
            raise ValueError("Different gated coverage")
        if full["solved"] != checks["cue"]["both_clips"]:
            raise ValueError("Different paired decisions")
        lexical = {k: tuple(map(tokens, row.words)) for k, row in inputs.items()}
        surface = {k: " ".join(t.strip() for t in row.words) for k, row in inputs.items()}
        same = [(k, v) for k, v in pairs if lexical[k] == lexical[v]]
        exact = [(k, v) for k, v in pairs if surface[k] == surface[v]]
        localized = [(k, v) for k, v in pairs if rows[k]["localized"] == rows[v]["localized"] == 1]
        matched = [(k, v) for k, v in pairs if rows[k]["exact"] and rows[v]["exact"]]
        single = [(k, v) for k, v in pairs if rows[k]["single"] and rows[v]["single"]]
        output[name] = {
            "all": full,
            "identical_surface": summarize(questions, rows, exact, exchangeable=True),
            "identical_normalized": summarize(questions, rows, same, exchangeable=True),
            "both_recognized": summarize(questions, rows, matched),
            "both_peaks_correct": summarize(questions, rows, localized),
            "one_peak_per_reference": summarize(questions, rows, single),
        }
    output["realigned_minus_raw"] = {}
    for key in ("localized", "cue"):
        left = {k: v[key] for k, v in per_view["v6_realigned"].items() if k in cp}
        right = {k: v[key] for k, v in per_view["v6_raw"].items() if k in cp}
        output["realigned_minus_raw"][key] = interval(questions, left, right)
    return rounded(output)


if __name__ == "__main__":
    payload = (json.dumps(audit(), indent=2, sort_keys=True) + "\n").encode()
    atomic(WORK / "check.json", payload)
    print(sha(payload))
