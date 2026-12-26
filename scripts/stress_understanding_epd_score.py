from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from statistics import fmean

from scripts.stress_understanding_epd import EPD, FILES, write_or_verify
from scripts.stress_understanding_epd_predict import (
    ARMS,
    EXPERIMENTS,
    PRIVATE,
    SOURCE,
    VIEWS,
    parse_rows,
    prompts,
)
from scripts.stress_understanding_source import ROOT, checked, encode, sha


def exact_sign(sums):
    units = [round(x * 2) for x in sums]
    if any(abs(u / 2 - x) > 1e-9 for u, x in zip(units, sums, strict=True)):
        raise ValueError("Nonintegral half-credit contrast")
    counts = Counter({0: 1})
    for size in units:
        update = Counter()
        for v, n in counts.items():
            update[v + size] += n
            update[v - size] += n
        counts = update
    observed = abs(sum(units))
    return sum(n for x, n in counts.items() if abs(x) >= observed) / counts.total()


def delta(values, baseline, clusters, *, exact=False):
    groups = defaultdict(list)
    for k, v in values.items():
        groups[clusters[k]].append(v - baseline[k])
    n = len(values)
    g = len(groups)
    if g < 2:
        raise ValueError("Insufficient independent prompts")
    sums = [sum(group) for group in groups.values()]
    avg = sum(sums) / n
    variance = sum((sum(group) - len(group) * avg) ** 2 for group in groups.values()) * g / (g - 1) / (n * n)
    radius = 1.96 * math.sqrt(variance)
    result = {
        "delta": avg,
        "ci95": [avg - radius, avg + radius],
        "clusters": g,
        "equal_prompt_delta": fmean(fmean(group) for group in groups.values()),
    }
    if exact:
        result["two_sided_prompt_sign_p"] = exact_sign(sums)
    return result


def estimate(values, pairs):
    n = len(values)
    eligible = [(a, b) for a, b in pairs.items() if a < b and a in values and b in values]
    answered = sum(x != 0.5 for x in values.values())
    correct = sum(x == 1 for x in values.values())
    return {
        "n": n,
        "accuracy": fmean(values.values()) if n else None,
        "answered": answered,
        "correct": correct,
        "conditional_accuracy": correct / answered if answered else None,
        "pairs": len(eligible),
        "both_decided": sum(values[a] != 0.5 and values[b] != 0.5 for a, b in eligible),
        "both_right": sum(values[a] == values[b] == 1 for a, b in eligible),
        "both_wrong": sum(values[a] == values[b] == 0 for a, b in eligible),
    }


def credits(rows, answers):
    scores = defaultdict(dict)
    for k, row in rows.items():
        label = answers[k]["label"]
        for method, guess in row["pred"].items():
            if method == "randomized":
                value = guess if label == 0 else 1 - guess
            else:
                value = 0.5 if guess is None else int(guess == label)
            scores[method][k] = value
    return scores


def controls(scores, pairs):
    return {
        m: estimate(values, pairs) if m != "randomized" else {"accuracy": fmean(values.values())}
        for m, values in sorted(scores.items())
    }


def metrics(rows, answers, pairs, groups):
    scores = credits(rows, answers)
    primary = scores["contrast"]
    hits = {
        k: len(set(row["mapped"]) & set(answers[k]["positions"])) / row["peaks"] if row["peaks"] else 0.0
        for k, row in rows.items()
    }
    actors = sorted({x["actor"] for x in answers.values()})

    def subset(keys):
        return estimate({k: primary[k] for k in keys}, pairs)

    by_actor = {name: subset(k for k in rows if answers[k]["actor"] == name) for name in actors}
    leave = [fmean(v for k, v in primary.items() if answers[k]["actor"] != name) for name in actors]
    same = [k for k, r in rows.items() if r["transcript"] == rows[pairs[k]]["transcript"]]
    exact = [
        k
        for k, r in rows.items()
        if r["transcript"] == r["reference"] and rows[pairs[k]]["transcript"] == r["reference"]
    ]
    if any(scores["other"][k] != 1 - primary[pairs[k]] for k in same):
        raise ValueError("Swapped cue did not replicate paired decision")
    paired = {k: int(primary[k] == primary[pairs[k]] == 1) for k in primary}
    result = {
        "methods": controls(scores, pairs),
        "advantages": {
            m: delta(primary, scores[m], groups, exact=m == "neutral") for m in scores if m != "contrast"
        },
        "joint_vs_neutral": delta(paired, {k: 0 for k in paired}, groups),
        "diagnostics": {
            "top1": fmean(hits.values()),
            "peaks_both_right": sum(k < j and hits[k] == hits[j] == 1 for k, j in pairs.items()),
            "top1_perfect": subset(k for k in rows if hits[k] == 1),
            "top1_missed": subset(k for k in rows if hits[k] == 0),
            "no_peak": sum(not r["peaks"] for r in rows.values()),
            "tied_peak": sum(r["peaks"] > 1 for r in rows.values()),
            "two_lexical_anchors": sum(all(r["candidates"]) for r in rows.values()),
            "two_scored_anchors": sum(all(r["available"]) for r in rows.values()),
            "word_edits": sum(r["edits"] for r in rows.values()),
            "reference_words": sum(r["n"] for r in rows.values()),
        },
        "same_input": subset(same),
        "exact_input": subset(exact),
        "same_input_advantage": delta({k: primary[k] for k in same}, scores["neutral"], groups, exact=True)
        if len({groups[k] for k in same}) > 1
        else None,
        "source_punctuation_exact": subset(k for k in rows if answers[k]["exact"]),
        "unambiguous_single_word": subset(k for k in rows if answers[k]["single"]),
        "gap_206": subset(k for k in rows if rows[k]["gate"]),
        "actors": by_actor,
        "leave_one_actor_range": [min(leave), max(leave)],
    }
    return result, primary


def check_pairs(queries, pairs, answers):
    if not queries.keys() == pairs.keys() == answers.keys():
        raise ValueError("Input and output records differ")
    for k, j in pairs.items():
        a, b = answers[k], answers[j]
        if k == j or pairs[j] != k or queries[k] != queries[j] or a["actor"] != b["actor"]:
            raise ValueError("Invalid matched pair")
        if {a["label"], b["label"]} != {0, 1} or set(a["positions"]) & set(b["positions"]):
            raise ValueError("Invalid contrast labels")
        for x in (a, b):
            if not x["positions"] or any(i < 0 or i >= len(queries[k][0]) for i in x["positions"]):
                raise ValueError("Invalid focus interval")


def oracle(queries, answers, bank):
    cards = {r["key"]: r for r in map(json.loads, bank.splitlines())}
    output = {}
    for k, q in queries.items():
        choices = cards[sha(encode(q))]["binary_predictions"]
        mask = sum(1 << i for i in answers[k]["positions"])
        output[k] = {"pred": {m: v for m, v in choices[mask].items() if m != "other"}}
    return output


def score(lock_sha):
    lock = json.loads(checked(EXPERIMENTS / "stress_epd_lock.json", lock_sha))
    plan = json.loads(checked(EXPERIMENTS / "stress_epd_protocol.json", lock["protocol"]))
    if plan["blind"] != lock["blind"]:
        raise ValueError("Unexpected sealed inputs")
    for name, digest in plan["code"].items():
        checked(ROOT / name, digest)
    for arm in ARMS:
        checked(EPD / "predictions" / (arm + ".jsonl"), lock["inputs"][arm])
    queries = prompts()
    pairs = {
        k: r["other"] for k, r in parse_rows(checked(PRIVATE / "pairs.jsonl", lock["blind"]["pairs"])).items()
    }
    bank = checked(PRIVATE / "bank.jsonl", lock["blind"]["bank"])
    predictions = {}
    for arm in VIEWS:
        rows = parse_rows(checked(PRIVATE / (arm + ".jsonl"), lock["arms"][arm]))
        if rows.keys() != queries.keys():
            raise ValueError("Incomplete predictions")
        predictions[arm] = rows
    answers = parse_rows(checked(EPD / FILES[3], SOURCE["fingerprints"][FILES[3]]))
    check_pairs(queries, pairs, answers)
    groups = {k: q[0] for k, q in queries.items()}
    result = {
        "prediction_lock": lock_sha,
        "oracle": controls(credits(oracle(queries, answers, bank), answers), pairs),
    }
    primary = {}
    for view, rows in predictions.items():
        result[view], primary[view] = metrics(rows, answers, pairs, groups)
    result["incremental_minus_raw"] = delta(primary["incremental"], primary["raw"], groups, exact=True)
    result["projected_incremental_minus_raw"] = delta(
        primary["incremental_projected"], primary["raw_projected"], groups, exact=True
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prediction-lock", required=True)
    result = score(p.parse_args().prediction_lock)
    blob = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    write_or_verify(EPD / "readout.json", blob, True)
    print(sha(blob))
    for arm in VIEWS:
        print(arm, result[arm]["methods"]["contrast"], result[arm]["advantages"]["neutral"])
