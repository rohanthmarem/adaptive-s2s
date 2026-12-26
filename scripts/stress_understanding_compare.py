import json
from collections import defaultdict
from statistics import fmean

from scripts.stress_understanding import WordNet, compare
from scripts.stress_understanding_audit import credit, exact_swap
from scripts.stress_understanding_eval import Input, predictions, project_all, rounded
from scripts.stress_understanding_gpu import load_requests, parse_log
from scripts.stress_understanding_lm import (
    BASELINE_SHA,
    EXPERIMENTS,
    LOCAL,
    MEASURED,
    PUBLIC,
)
from scripts.stress_understanding_lm_eval import MAP_SHA, estimate, measure
from scripts.stress_understanding_source import (
    WORK,
    atomic,
    cast,
    checked,
    contraprost,
    resource,
    sha,
    stress_test,
)


def select(items, keys, symbolic, model):
    pairs = [(k, items[k]["other"]) for k in keys if k < items[k]["other"]]
    ordered = [k for pair in pairs for k in pair]
    correct = {k: model[k]["accuracy"] for k in ordered}
    strict = {k: model[k]["both_orders"] for k in ordered}
    identical = all(set(items[k]["no_cue"]) == set(items[v]["no_cue"]) for k, v in pairs)
    result = {
        "pairs": len(pairs),
        "symbolic": fmean(symbolic[k] for k in ordered),
        "lm": fmean(correct.values()),
        "delta": estimate(items, {k: correct[k] - symbolic[k] for k in ordered}),
        "both_orders_delta": estimate(items, {k: strict[k] - int(symbolic[k] == 1) for k in ordered}),
        "lm_solved": sum(strict[k] * strict[v] for k, v in pairs),
        "symbolic_solved": sum(symbolic[k] == symbolic[v] == 1 for k, v in pairs),
        "solved_delta": estimate(
            items, {k: strict[k] * strict[v] - int(symbolic[k] == symbolic[v] == 1) for k, v in pairs}
        ),
    }
    if identical:
        result["exact_pair_exchange_two_sided_p"] = exact_swap(
            [round(4 * (correct[k] + correct[v] - 1)) for k, v in pairs]
        )
    return result


def compare_arm(questions, items, inputs, scores, db, ref, *, acoustic=False):
    symbolic = {}
    model = {}
    for q in questions:
        row = items[q.id]
        if q.label != row["label"]:
            raise ValueError("Changed reference index")
        x = inputs[q.id]
        symbolic[q.id] = (
            credit(
                *(compare(x.words, order, db).choose(x.focus) for order in (q.options, q.options[::-1])),
                q.label,
            )
            if x.focus
            else 0.5
        )
        model[q.id] = measure(row["cue"], row["label"], scores)
    if round(fmean(symbolic.values()), 6) != ref["contrast"]["cue"]["accuracy"]:
        raise ValueError("First readout did not reproduce")
    keys = [k for k, r in items.items() if r["other"]]
    groups = {"paired": keys}
    exact = [k for k in keys if set(items[k]["no_cue"]) == set(items[items[k]["other"]]["no_cue"])]
    if len(exact) != len(keys):
        groups["identical_bytes"] = exact
    if acoustic:
        gold = {q.id: q.positions for q in questions}
        groups["single_stress"] = [k for k in keys if len(gold[k]) == len(gold[items[k]["other"]]) == 1]
        _, _, hits = project_all(questions, inputs)
        groups["both_located"] = [k for k in keys if hits[k] == hits[items[k]["other"]] == 1]
    return {name: select(items, ids, symbolic, model) for name, ids in groups.items() if ids}


def compare_all(rows, scores):
    first = json.loads(checked(EXPERIMENTS / "stress_readout.json", BASELINE_SHA))
    db = WordNet(resource("english-wordnet-2025.zip"))
    groups = defaultdict(dict)
    for row in rows:
        if row["arm"] != "invariance":
            groups[row["arm"]][row["id"]] = row
    output = {}
    questions = stress_test()
    for name in MEASURED:
        source = checked(WORK / (name + ".jsonl"), first[name]["sha256"])
        inputs = predictions(source, questions)
        output[name] = compare_arm(
            questions, groups[name], inputs, scores, db, first[name]["observed"], acoustic=True
        )
    for name, data, reference in (
        ("oracle", questions, "StressTest"),
        ("CAST", cast(), "CAST"),
        ("ContraProST", contraprost(), "ContraProST"),
    ):
        inputs = {q.id: Input.oracle(q) for q in data}
        output[name] = compare_arm(data, groups[name], inputs, scores, db, first[reference + "_oracle"])
    return rounded(output)


def main():
    requests = set(load_requests((PUBLIC / "requests.jsonl").read_bytes()))
    raw = (PUBLIC / "scores.jsonl").read_bytes()
    _, _, scores, done = parse_log(raw, requests)
    if not done:
        raise ValueError("Cross-reader comparison requires a complete run")
    rows = [json.loads(line) for line in checked(LOCAL / "map.jsonl", MAP_SHA).splitlines()]
    report = {
        "kind": "secondary_matched_reader_comparison",
        "scores": sha(raw),
        "baseline": BASELINE_SHA,
        "arms": compare_all(rows, scores),
    }
    atomic(LOCAL / "comparison.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
