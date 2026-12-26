import csv
import json
import math
import random
from collections import Counter
from itertools import combinations
from statistics import fmean, median
from time import perf_counter_ns

from scripts.stress_understanding import WordNet, tokens
from scripts.stress_understanding_eval import Input, predictions, project, rounded
from scripts.stress_understanding_gpu import load_requests, parse_log
from scripts.stress_understanding_lm import (
    BASELINE_SHA,
    EXPERIMENTS,
    FACTS,
    MEASURED,
    PLAN,
    PUBLIC,
    render,
)
from scripts.stress_understanding_lm_eval import estimate, payoff
from scripts.stress_understanding_rank import FEATURES, Alternates, fit
from scripts.stress_understanding_replay import NEW_SHA, RAW_SHA, evidence, summarize
from scripts.stress_understanding_source import (
    APPLE_TABLES,
    ROOT,
    WORK,
    atomic,
    cast,
    checked,
    contraprost,
    counterparts,
    encode,
    resource,
    sha,
    stress_test,
)

PROTOCOL = "334acdede39aabb7a031135fa42ed9dfc43f1a475f103a36c54d58192aec198d"


def partitions(apple, external):
    domains = {}
    for name in APPLE_TABLES:
        with resource(name).open(encoding="utf-8-sig", newline="") as source:
            for r in csv.DictReader(source):
                if r["category"] == "Sentence Stress":
                    domains.setdefault(r["sentence"].casefold(), r["domain"].strip().casefold())

    def domain(q):
        return domains[q.text.casefold()]

    held = {d for d in domains.values() if int(sha(("material1\n" + d).encode()), 16) % 5 == 0}
    training = [q for q in apple if domain(q) not in held]
    holdout = [q for q in apple if domain(q) in held]
    test = external + holdout
    prompts = {tokens(q.text) for q in training}
    options = {tokens(x) for q in training for x in q.options}
    if (
        len(training) != 798
        or len(holdout) != 288
        or prompts & {tokens(q.text) for q in test}
        or options & {tokens(x) for q in test for x in q.options}
        or prompts & {tokens(x) for r in FACTS for x in r[:2]}
        or options & {tokens(x) for r in FACTS for x in r[2:]}
        or any(len(counterparts(part)) != len(part) for part in (training, holdout))
    ):
        raise ValueError("Invalid training boundary")
    stats = {
        "training_domains": len({domain(q) for q in training}),
        "heldout_domains": len(held),
        "training_digest": sha(encode(sorted(q.id for q in training))),
        "heldout_digest": sha(encode(sorted(q.id for q in holdout))),
        "shared_prompts": 0,
        "shared_readings": 0,
    }
    return training, holdout, stats


def confidence(scores, words, focus, options):
    requests = [sha(render(words, focus, readings).encode()) for readings in (options, options[::-1])]
    if not all(k in scores for k in requests):
        raise ValueError("Uncached exact order")
    return evidence(requests, scores)


def train(data, scores, db):
    samples = []
    for q in data:
        x = Input.oracle(q)
        base = confidence(scores, x.words, (), q.options)
        marked = confidence(scores, x.words, x.focus, q.options)
        samples.append((Alternates.build(x.words, q.options, base, db), x.focus, marked, q.label))
    return fit(samples)


def positions(q, x, other, exhaustive):
    yield "no_cue", [()]
    yield "cue", [x.focus]
    yield "shift", [tuple((i + 1) % len(x.words) for i in x.focus)]
    if other is not None:
        yield "swap", [other.focus if x.words == other.words else project(other, x.words)[0].focus]
    if exhaustive:
        yield "shuffle", combinations(x.eligible, len(x.focus))
    else:
        rng = random.Random(str(PLAN["shuffle"]["seed"]) + q.id)
        yield "shuffle", [tuple(rng.sample(x.eligible, len(x.focus)))]


def grade(margin, label):
    return payoff((1 - 2 * label) * margin)


def oracle(items):
    return {q.id: Input.oracle(q) for q in items}


def evaluate(data, inputs, model, scores, db, *, exhaustive=True):
    cp = counterparts(data)
    items = {}
    values = {}
    two = {}
    four = {}
    guards = Counter()
    durations = []
    for q in data:
        x = inputs[q.id]
        k = q.id
        items[k] = {"cluster": q.text, "other": cp.get(k)}
        neutral = confidence(scores, x.words, (), q.options)
        prefill = confidence(scores, x.words, x.focus, q.options)
        started = perf_counter_ns()
        rep = Alternates.build(x.words, q.options, neutral, db)
        margin = model.score(rep, x.focus, prefill)
        durations.append((perf_counter_ns() - started) / 1000)
        if not math.isfinite(margin):
            raise ValueError("Non-finite decision")
        reverse = Alternates.build(x.words, q.options[::-1], -neutral, db)
        if not math.isclose(margin, -model.score(reverse, x.focus, -prefill), abs_tol=1e-12):
            raise ValueError("Option order changed the chosen reading")
        guards[model.guard(rep) or "ranked"] += 1
        two[k] = grade(prefill, q.label)
        four[k] = grade(prefill - neutral, q.label)
        values[k] = {}
        for name, focus_groups in positions(q, x, inputs.get(cp.get(k)), exhaustive):
            answers = []
            for group in focus_groups:
                cue = confidence(scores, x.words, group, q.options)
                answers.append(grade(model.score(rep, group, cue), q.label))
            values[k][name] = (
                fmean(answers),
                answers.count(1.0) / len(answers),
                answers.count(0.5) / len(answers),
            )
    result = summarize(items, values)
    result["guards"] = dict(guards)
    result["versus_qwen"] = {}
    for name, reference in (("two_reads", two), ("four_reads", four)):
        result["versus_qwen"][name] = {
            "paired_accuracy": fmean(reference[k] for k in cp),
            "both_correct": sum(reference[k] == reference[v] == 1 for k, v in cp.items() if k < v),
            "difference": estimate(items, {k: values[k]["cue"][0] - reference[k] for k in cp}),
            "both_correct_difference": estimate(
                items,
                {
                    k: values[k]["cue"][1] * values[v]["cue"][1] - int(reference[k] == reference[v] == 1)
                    for k, v in cp.items()
                    if k < v
                },
            ),
        }
    exact = {
        k: items[k]
        for k, v in cp.items()
        if " ".join(w.strip() for w in inputs[k].words) == " ".join(w.strip() for w in inputs[v].words)
    }
    if len(exact) != len(cp):
        result["identical_input"] = summarize(exact, values)
    return result, {
        "n": len(durations),
        "median_us": median(durations),
        "p95_us": sorted(durations)[math.ceil(0.95 * len(durations)) - 1],
    }


def facts(model, scores, db):
    neutral = []
    marks = []
    retained = []
    pairs = []
    guards = Counter()
    for yes, no, a, b in FACTS:
        group = []
        for label, t in enumerate((yes, no)):
            words = t.split()
            base = confidence(scores, words, (), (a, b))
            rep = Alternates.build(words, (a, b), base, db)
            guards[model.guard(rep) or "ranked"] += 1
            original = grade(base, label)
            values = []
            for i in range(len(words)):
                cue = confidence(scores, words, (i,), (a, b))
                values.append(grade(model.score(rep, (i,), cue), label))
            neutral.append(original)
            marks.extend(values)
            retained.append(original == 1 and min(values) < 1)
            group.append((original == 1, min(values) == 1))
        pairs.append(group)
    return {
        "utterances": len(neutral),
        "pairs": len(pairs),
        "positions": len(marks),
        "guards": dict(guards),
        "neutral_accuracy": fmean(neutral),
        "marked_accuracy": fmean(marks),
        "originally_correct": neutral.count(1),
        "lost_at_any_position": sum(retained),
        "neutral_correct_pairs": sum(all(a for a, _ in pair) for pair in pairs),
        "both_polarities_all_positions": sum(all(a and b for a, b in pair) for pair in pairs),
        "boundary_pass": not any(retained),
    }


def main():
    checked(EXPERIMENTS / "stress_rank_protocol.json", PROTOCOL)
    first = json.loads(checked(EXPERIMENTS / "stress_readout.json", BASELINE_SHA))
    keys = set(load_requests((PUBLIC / "requests.jsonl").read_bytes()))
    _, _, scores, done = parse_log(checked(PUBLIC / "scores.jsonl", RAW_SHA), keys)
    if not done:
        raise ValueError("Expected complete frozen responses")
    db = WordNet(resource("english-wordnet-2025.zip"))
    stress = stress_test()
    contexts = cast()
    training, holdout, split = partitions(contraprost(), stress + contexts)
    started = perf_counter_ns()
    model = train(training, scores, db)
    latencies = {"training_ms": (perf_counter_ns() - started) / 1e6}
    measurements = {}
    result = {
        "protocol": PROTOCOL,
        "score_archive": RAW_SHA,
        "incremental": NEW_SHA,
        "split": split,
        "neutral_q90": model.threshold,
        "weights": dict(zip(FEATURES, model.weights, strict=True)),
        "results": measurements,
    }
    views = {
        "apple_fit": (training, oracle(training), False),
        "apple_heldout": (holdout, oracle(holdout), False),
        "CAST": (contexts, oracle(contexts), False),
        "oracle": (stress, oracle(stress), True),
    }
    for name in MEASURED:
        source = checked(WORK / (name + ".jsonl"), first[name]["sha256"])
        views[name] = (stress, predictions(source, stress), True)
    raw = checked(ROOT / "out/encoder_v6/alignment/decoded.json", NEW_SHA)
    views["incremental"] = (stress, predictions(encode(json.loads(raw)["rows"]), stress), True)
    for label, (data, inputs, exact) in views.items():
        measurements[label], latencies[label] = evaluate(data, inputs, model, scores, db, exhaustive=exact)
    result["facts"] = facts(model, scores, db)
    for name, report in (("learned", result), ("learned_latency", latencies)):
        data = (json.dumps(rounded(report), sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
        atomic(WORK / (name + ".json"), data)
        print(name, sha(data))


if __name__ == "__main__":
    main()
