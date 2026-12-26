import json
import math
from collections import Counter, defaultdict
from statistics import fmean

from scripts.stress_understanding import WordNet
from scripts.stress_understanding_eval import (
    calibration,
    predictions,
    project_all,
    rounded,
    run,
)
from scripts.stress_understanding_gpu import load_requests, parse_log
from scripts.stress_understanding_lm import EXPERIMENTS, LOCAL, PUBLIC, Requests
from scripts.stress_understanding_lm_eval import (
    CASES,
    MAP_SHA,
    assess,
    estimate,
    required,
)
from scripts.stress_understanding_source import (
    ROOT,
    WORK,
    atomic,
    checked,
    encode,
    resource,
    sha,
    stress_test,
)

FOLLOWUP = WORK / "evaluation/followup"
RAW_SHA = "0449633a0ad695de680237551b89e128616d9fe84a73699e8b676264777eee3a"
RESULT_SHA = "8a31241e38e6602934e59df5cdb8863f94bfd23fe59295603fdea7895ec0ab4c"
NEW_SHA = "6943b6ed2e4314231c018e5fa472604cf10d655f12d4a4b197c8aab4908d6628"


def evidence(order, scores):
    a, b, _ = scores[order[0]]
    c, d, _ = scores[order[1]]
    return ((a - b) - (c - d)) / 2


def decide(order, scores, neutral=None):
    value = evidence(order, scores)
    if neutral is not None:
        value -= evidence(neutral, scores)
    return None if value == 0 else int(value < 0)


def credit(order, label, scores, neutral=None):
    choice = decide(order, scores, neutral)
    return 0.5 if choice is None else float(choice == label)


def outcomes(row, scores, subtract):
    base = row["no_cue"] if subtract else None
    data = {}
    for condition in CASES:
        if condition not in row:
            continue
        orders = row[condition] if condition == "shuffle" else [row[condition]]
        marks = [credit(order, row["label"], scores, base) for order in orders]
        data[condition] = (fmean(marks), marks.count(1.0) / len(marks), marks.count(0.5) / len(marks))
    return data


def summarize(items, values):
    pairs = [(k, r["other"]) for k, r in items.items() if r["other"] in items and k < r["other"]]
    paired = [k for pair in pairs for k in pair]
    result = {"paired": len(pairs), "conditions": {}, "cue_minus": {}}
    for condition in CASES:
        subset = [k for k in items if condition in values[k]]
        if not subset:
            continue
        rows = {k: values[k][condition] for k in subset}
        result["conditions"][condition] = {
            "clips": len(rows),
            "accuracy": fmean(v[0] for v in rows.values()),
            "ties": math.fsum(v[2] for v in rows.values()),
            "paired_accuracy": fmean(rows[k][0] for k in paired) if paired else None,
            "paired_ties": math.fsum(rows[k][2] for k in paired),
            "both_correct": math.fsum(rows[k][1] * rows[v][1] for k, v in pairs),
        }
        if condition != "cue":
            result["cue_minus"][condition] = {
                "accuracy": estimate(items, {k: values[k]["cue"][0] - rows[k][0] for k in paired}),
                "both_correct": estimate(
                    items,
                    {
                        k: values[k]["cue"][1] * values[v]["cue"][1] - rows[k][1] * rows[v][1]
                        for k, v in pairs
                    },
                ),
            }
    return result


def diagnostics(rows, scores, locked):
    items = {r["id"]: r for r in rows}
    result = {}
    for method, metric, subtract in (("two_reads", "symmetrized", False), ("four_reads", "cue_only", True)):
        values = {k: outcomes(r, scores, subtract) for k, r in items.items()}
        summary = summarize(items, values)
        for case, row in summary["conditions"].items():
            if case == "no_cue" and subtract:
                if row["ties"] != row["clips"]:
                    raise ValueError("A prompt cannot provide evidence against itself")
                continue
            if round(row["accuracy"], 6) != round(locked["conditions"][case][metric], 6):
                raise ValueError("Published single-clip diagnostic changed")
        result[method] = summary
        identical = {
            k: r
            for k, r in items.items()
            if r["other"] in items and set(r["no_cue"]) == set(items[r["other"]]["no_cue"])
        }
        if len(identical) != 2 * summary["paired"]:
            summary["identical_prompt"] = summarize(identical, values)
    result["letter_pairs"] = dict(
        Counter(
            "".join(
                "A" if scores[k][0] > scores[k][1] else "B" if scores[k][0] < scores[k][1] else "="
                for k in r["cue"]
            )
            for r in rows
        )
    )
    return result


def factual(rows, scores, subtract):
    pairs = defaultdict(list)
    neutral, marked = [], []
    spoiled = 0
    for row in rows:
        baseline = credit(row["no_cue"], row["label"], scores)
        controls = [
            credit(order, row["label"], scores, row["no_cue"] if subtract else None)
            for order in row["positions"]
        ]
        neutral.append(baseline)
        marked.extend(controls)
        pairs[row["pair"]].append((baseline == 1, min(controls) == 1))
        spoiled += int(baseline == 1 and min(controls) < 1)
    return {
        "pairs": len(pairs),
        "unmarked_two_read_accuracy": fmean(neutral),
        "marked_accuracy": fmean(marked),
        "marked_ties": marked.count(0.5),
        "all_positions_both_polarities": sum(all(a and b for a, b in members) for members in pairs.values()),
        "initially_correct": neutral.count(1),
        "lost_at_some_placement": spoiled,
    }


def coverage(rows, known):
    all_keys = set().union(*(required(r) for r in rows))
    return {
        "unique_required": len(all_keys),
        "unique_exact": len(all_keys & known),
        "complete_clips": sum(required(r) <= known for r in rows),
        "cue_clips": sum(set(r["cue"]) <= known for r in rows),
        "clips": len(rows),
    }


def records():
    requests = set(load_requests((PUBLIC / "requests.jsonl").read_bytes()))
    raw = checked(PUBLIC / "scores.jsonl", RAW_SHA)
    _, _, scores, done = parse_log(raw, requests)
    if not done:
        raise ValueError("Requires complete archive")
    rows = [json.loads(s) for s in checked(LOCAL / "map.jsonl", MAP_SHA).splitlines()]
    locked = json.loads(checked(EXPERIMENTS / "stress_lm_readout.json", RESULT_SHA))["results"]
    if rounded(assess(rows, scores)) != locked:
        raise ValueError("First readout did not reproduce")
    return rows, scores, locked


def initial(rows, scores, locked):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    controls = groups.pop("invariance")
    return {
        "source": RESULT_SHA,
        "scope": "secondary_aggregate_statistics_and_posthoc_joint_diagnostics",
        "two_reads": "(log_odds_forward-log_odds_reversed)/2",
        "four_reads": "two_reads(cue)-two_reads(neutral)",
        "arms": {k: diagnostics(group, scores, locked[k]) for k, group in groups.items()},
        "invariance": {
            name: factual(controls, scores, subtract)
            for name, subtract in (("two_reads", False), ("four_reads", True))
        },
    }


def replay(raw, questions, scores, db):
    data = encode(json.loads(raw)["rows"])
    inputs = predictions(data, questions)
    _, recognition, hits = project_all(questions, inputs)
    req = Requests()
    req.add("incremental", questions, inputs, 0)
    match = coverage(req.rows, scores.keys())
    report = {
        "source": sha(raw),
        "acoustic_rows": sha(data),
        "scores": RAW_SHA,
        "kind": "posthoc_cached_prompt_replay",
        "coverage": match,
        "recognition": recognition,
        "calibration": calibration(questions, inputs, hits),
        "symbolic": run(questions, inputs, db, hits, gap=206),
    }
    if match["complete_clips"] == match["clips"]:
        report["lm"] = assess(req.rows, scores)["incremental"]
        report["diagnostics"] = diagnostics(req.rows, scores, report["lm"])
    return report


def save(name, report):
    raw = (json.dumps(rounded(report), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path = FOLLOWUP / name
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Preserve existing {name}")
    atomic(path, raw)
    print(name, sha(raw))


def main():
    FOLLOWUP.mkdir(parents=True, exist_ok=True)
    rows, scores, locked = records()
    save("order.json", initial(rows, scores, locked))
    raw = checked(ROOT / "out/encoder_v6/alignment/decoded.json", NEW_SHA)
    save(
        "incremental.json", replay(raw, stress_test(), scores, WordNet(resource("english-wordnet-2025.zip")))
    )


if __name__ == "__main__":
    main()
