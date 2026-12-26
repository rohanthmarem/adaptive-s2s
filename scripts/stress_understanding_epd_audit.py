from __future__ import annotations

import argparse
import json
import platform
import random
from collections import Counter
from statistics import median, quantiles
from time import perf_counter_ns

from scripts.stress_understanding_audit import credit
from scripts.stress_understanding_continuation import changed, choose
from scripts.stress_understanding_epd import EPD, write_or_verify
from scripts.stress_understanding_epd_predict import (
    ARMS,
    EXPERIMENTS,
    PRIVATE,
    measured_inputs,
    parse_rows,
    prompts,
    reindex,
)
from scripts.stress_understanding_epd_score import delta, estimate
from scripts.stress_understanding_eval import predictions
from scripts.stress_understanding_lm import FACTS
from scripts.stress_understanding_source import (
    WORK,
    cast,
    checked,
    contraprost,
    counterparts,
    stress_test,
)

PRIOR_ASR = "030fa058116a54ee818afbad5c13ba7700eb4902a3794c9450b5c9460ff6bf12"


def decision(words, choices, codes):
    return choose(changed(words, choices), codes)


def transfer(questions, measured=None):
    pairs = counterparts(questions)
    scores = {}
    groups = {}
    for q in questions:
        if q.id not in pairs:
            continue
        if measured is None:
            words = q.text.split()
            codes = tuple(255 if i in q.positions else 1 for i in range(len(words)))
        else:
            words = measured[q.id].words
            codes = measured[q.id].codes
        a, b = (decision(words, options, codes) for options in (q.options, q.options[::-1]))
        scores[q.id] = credit(a, b, q.label)
        groups[q.id] = q.text
    return {**estimate(scores, pairs), "gain": delta(scores, dict.fromkeys(scores, 0.5), groups)}


def factual_probe():
    counts = Counter()
    for yes, no, a, b in FACTS:
        for label, text in enumerate((yes, no)):
            words = text.split()
            answers = set()
            for j in range(len(words)):
                codes = tuple(255 if i == j else 1 for i in range(len(words)))
                left, right = (decision(words, order, codes) for order in ((a, b), (b, a)))
                value = credit(left, right, label)
                counts["positions"] += 1
                counts["answered"] += int(value != 0.5)
                counts["wrong"] += int(value == 0)
                if left is not None:
                    answers.add(left)
            counts["sentences"] += 1
            counts["any_answer"] += int(bool(answers))
            counts["conflicting"] += int(len(answers) > 1)
    return dict(counts)


def controls():
    prior = stress_test()
    raw = checked(WORK / "v6_realigned.jsonl", PRIOR_ASR)
    return {
        "scope": "previously_exposed_non_continuation_controls",
        "stress_asr": transfer(prior, predictions(raw, prior)),
        "stress_oracle": transfer(prior),
        "apple_oracle": transfer(contraprost()),
        "cast_oracle": transfer(cast()),
        "fact_intervention": factual_probe(),
    }


def latency(workload, repeats):
    randomizer = random.Random(126)
    times = []
    for _ in range(repeats):
        randomizer.shuffle(workload)
        for words, options, codes, stored in workload:
            start = perf_counter_ns()
            guess = decision(words, options, codes)
            times.append(perf_counter_ns() - start)
            if guess != stored:
                raise ValueError("Archived prediction mismatch")
    buckets = quantiles(times, n=100, method="inclusive")
    return {"n": len(times), "median_ns": median(times), "p95_ns": buckets[94], "p99_ns": buckets[98]}


def benchmark(digest):
    lock = json.loads(checked(EXPERIMENTS / "stress_epd_lock.json", digest))
    queries = prompts()
    result = {
        "lock": digest,
        "scope": "single_order_matching_and_choice_only",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "passes": 7,
    }
    for arm in ARMS:
        source = checked(EPD / "predictions" / (arm + ".jsonl"), lock["inputs"][arm])
        measured, _ = measured_inputs(queries, source)
        records = parse_rows(checked(PRIVATE / (arm + ".jsonl"), lock["arms"][arm]))
        workload = []
        for k, (clause, choices) in queries.items():
            raw = measured[k]
            observed = reindex(raw, clause)[0] if arm == "reference" else raw
            workload.append((observed.words, choices, observed.codes, records[k]["pred"]["contrast"]))
        result[arm] = latency(workload, result["passes"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prediction-lock")
    opts = p.parse_args()
    if opts.prediction_lock:
        info = benchmark(opts.prediction_lock)
    else:
        info = controls()
        write_or_verify(
            EPD / "negative.json", (json.dumps(info, indent=2, sort_keys=True) + "\n").encode(), True
        )
    print(json.dumps(info, indent=2, sort_keys=True))
