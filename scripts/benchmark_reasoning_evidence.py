import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import EXPERIMENT, describe_us, digest, source_hashes
from benchmark_reasoning_tree import fraction_of, render, renumber
from fit_reasoning_reliability import scores
from reasoning_evidence_data import FIT, MODEL, PROTOCOL, datasets, manifests
from reasoning_evidence_holds import mathwell, prior_index, umwp
from train_reasoning_evidence import TRIALS, refit
from train_reasoning_tree import group

from inkling_duplex.reasoning_edges import Edges
from inkling_duplex.reasoning_evidence import predict
from inkling_duplex.reasoning_learned import plan_reasoning
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_reliability import (
    evidence_model,
    inspect_evidence,
    scope,
    support,
)
from inkling_duplex.reasoning_review import inspect_arithmetic, review_model
from inkling_duplex.reasoning_tree import parse_story

FROZEN = "3b45f1c227056e3af156a9e155d0f96fafbacc91"
ARMS = (
    "roles",
    "v5_raw",
    "v5_filtered",
    "bag",
    "blind",
    "complete",
    "partial",
    "in_scope",
    "verified",
    "verified_all_operands",
)


def attempt(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Unsupported:
        return None


def runtime(function, text, results, name):
    t = perf_counter_ns()
    result = function(text)
    elapsed = perf_counter_ns() - t
    results[name].append(elapsed)
    if name == "verified":
        results["returned" if result else "deferred"].append(elapsed)
    return result


def value(y):
    return y.value if hasattr(y, "value") else y


def correct(r, y):
    return y is not None and r.reference is not None and r.reference == value(y)


def score(stats, r, y):
    stats["n"] += 1
    if r.label == "numeric":
        stats["answerable"] += 1
        if y is not None:
            match = correct(r, y)
            stats["proposals"] += 1
            stats["correct"] += match
            stats["wrong"] += not match
            if getattr(y, "omitted", ()):
                stats["partial"] += 1
                stats["partial_correct"] += match
    elif r.label == "unsolvable":
        stats["unsolvable"] += 1
        stats["false_proposals"] += y is not None
    else:
        stats["unscored"] += 1
        stats["unscored_proposals"] += y is not None


def run(r, controls, timing, rejected):
    visible = r.text
    answers = dict.fromkeys(ARMS)
    answers["roles"] = fraction_of(runtime(plan_reasoning, visible, timing, "roles"))
    answers["v5_filtered"] = runtime(inspect_arithmetic, visible, timing, "v5_filtered")
    selection = runtime(inspect_evidence, visible, timing, "verified")
    m = evidence_model()
    try:
        p = parse_story(visible)
    except Unsupported as e:
        rejected["parse_" + (str(e) or "number")] += 1
        return None, answers, None
    answers["v5_raw"] = attempt(review_model().factored.predict, p, 1)
    for name, model in controls.items():
        answers[name] = attempt(predict, p, model)
    answers["complete"] = attempt(predict, p, m.ranker, complete=True)
    y = answers["partial"] = attempt(predict, p, m.ranker)
    confidence = None
    try:
        scope(visible, p)
    except Unsupported as e:
        rejected[str(e) or "scope"] += 1
    else:
        if y:
            answers["in_scope"] = y
            confidence = support(p, y, m.verifier)
            if confidence > m.threshold:
                answers["verified"] = y
                if not y.omitted:
                    answers["verified_all_operands"] = y
        else:
            rejected["evaluation"] += 1
    if answers["verified"] != (selection.proposal if selection else None):
        raise ValueError("Public API diverged from instrumented result")
    return p, answers, confidence


def interventions(stats, fn, r, p, y):
    original = r.text
    stats["proposed"] += 1
    for name, t in (
        ("store", "Please store this question for me. " + original),
        ("quote", "I want you to read the following aloud. " + original),
        ("correction", original + " Sorry, I meant 17."),
        ("no_question", " ".join(render(p, p.values)[: p.query])),
    ):
        stats[name + "_proposed"] += fn(t) is not None
    if r.label != "numeric":
        return
    stats["scored"] += 1
    for name, t in (
        ("extraneous", "A neighbor has 17 zebras. " + original),
        ("unpunctuated", re.sub(r"[?,!]|(?<!\d)\.|\.(?!\d)", " ", original.lower())),
    ):
        changed = fn(t)
        if changed is None:
            continue
        z = getattr(changed, "proposal", changed)
        stats[name + "_proposed"] += 1
        stats[name + "_wrong"] += not correct(r, z)
        stats[name + "_changed"] += z.value != y.value
    modified = renumber(p)
    revised = fn(" ".join(render(modified, modified.values)))
    if revised:
        a = getattr(revised, "proposal", revised)
        stats["renumbered_returned"] += 1
        stats["renumbered_same_program"] += (
            y.equation == a.equation if hasattr(y, "equation") else y.expression == a.expression
        )


def linked(examples, outcomes, overlap):
    statistics = defaultdict(lambda: defaultdict(Counter))
    by_key = {r.key: r for r in examples}
    for item in examples:
        if item.original is None:
            continue
        clean = by_key[item.original]
        for name in ARMS:
            good, bad = outcomes[clean.key][name], outcomes[item.key][name]
            for family in (
                "all",
                "source_" + clean.origin,
                "cause_" + str(item.cause),
                "original_" + overlap[clean.key],
            ):
                c = statistics[family][name]
                c["pairs"] += 1
                c["original_correct"] += correct(clean, good)
                c["false_on_edit"] += bad is not None
                c["original_correct_edit_rejected"] += correct(clean, good) and bad is None
                c["both_proposed"] += good is not None and bad is not None
    return statistics


def exposure(index, name, r, p):
    if name == "mathwell" and r.key == 0:
        return "dataset_preview"
    if r.text.strip() in index.texts:
        return "exact"
    return index.kind(r.text, p)


def study(name, rows, index, controls):
    timing = defaultdict(list)
    rejected = Counter()
    arms = defaultdict(lambda: defaultdict(Counter))
    group_stats = defaultdict(lambda: defaultdict(Counter))
    classification = Counter()
    interventions_by_arm = defaultdict(Counter)
    times = {}
    outcomes = {}
    overlaps = {}
    observed = set()
    wrong = defaultdict(list)
    risks = defaultdict(lambda: defaultdict(list))
    ranker = evidence_model()
    for i, r in enumerate(rows):
        p, answers, confidence = run(r, controls, timing, rejected)
        prior = exposure(index, name, r, p)
        overlaps[r.key] = prior
        classification[r.label] += 1
        subsets = ["all", "prior_" + prior]
        if p:
            key = group(p)
            if p.positions[-1] < p.query < len(p.tokens):
                subsets.append("question_ablation_match")
            if prior == "different":
                if key not in observed:
                    subsets.append("first_per_unmatched_parseable_template")
                observed.add(key)
        for arm, y in answers.items():
            for subset in subsets:
                score(arms[subset][arm], r, y)
            if arm in ("v5_filtered", "partial", "verified"):
                score(group_stats[r.origin][arm], r, y)
            if y is not None and arm in ("v5_filtered", "verified"):
                if r.label in {"numeric", "unsolvable"} and not correct(r, y):
                    wrong[arm].append([r.key, r.label, prior])
                interventions(
                    interventions_by_arm[arm],
                    inspect_arithmetic if arm == "v5_filtered" else inspect_evidence,
                    r,
                    p,
                    y,
                )
        if confidence is not None and r.label in {"numeric", "unsolvable"}:
            y = answers["in_scope"]
            for subset in ["all", "no_prior_match"] if prior == "different" else ["all"]:
                record = (correct(r, y), y)
                risks[subset]["raw_score"].append((support(p, y, None), *record))
                risks[subset]["verifier"].append((confidence, *record))
        if r.original is not None or name == "umwp":
            outcomes[r.key] = answers
        if (i + 1) % 1000 == 0:
            print(name, i + 1, arms["all"]["verified"], flush=True)
    for key, values in timing.items():
        times[key] = describe_us(values)
    return {
        "rows": len(rows),
        "labels": classification,
        "previous_exposure": Counter(overlaps.values()),
        "summary": arms,
        "by_source": group_stats,
        "abstention": rejected,
        "verifier_threshold": ranker.threshold,
        "risk_eligible_scored": {
            "population": "identical_in_scope_programs_including_unanswerable_items_as_errors",
            "scores": {
                k: {mode: scores(sorted(g, key=lambda x: -x[0])) for mode, g in group.items()}
                for k, group in risks.items()
            },
        },
        "interventions_conditioned_on_original_acceptance": interventions_by_arm,
        "proposed_but_wrong_or_unsolvable": wrong,
        "matched": linked(rows, outcomes, overlaps) if name == "umwp" else {},
        "timing": times,
    }


def evaluate():
    fit = json.loads(FIT.read_text())
    report = json.loads(TRIALS.read_text())
    if (
        digest(MODEL) != fit["model"]
        or digest(PROTOCOL) != fit["protocol"]
        or digest(TRIALS) != fit["trials"]
    ):
        raise ValueError("Wrong evaluation inputs")
    texts = []
    data, _ = datasets(prior_texts=texts)
    if manifests(data) != report["splits"]:
        raise ValueError("Changed data split")
    controls = {k: Edges(**m) for k, m in refit(data["ranker"], report["models"], ["bag", "blind"])}
    del data
    index = prior_index(texts)
    ret = {
        "freeze": FROZEN,
        "model": digest(MODEL),
        "protocol": digest(PROTOCOL),
        "code": source_hashes(),
        "measure": "exact_scalar_match_with_no_unit_or_fluency_claim",
        "prior_corpora": [
            "asdiv",
            "cogcomp",
            "svamp",
            "gsm8k_train",
            "spoken_mqa_single_step",
            "spoken_mqa_multi_step_including_gsm8k_test",
        ],
        "prior_distinct_texts": len(index.texts),
        "timing": "warm_cpu_excluding_scoring_and_input_download",
        "tests": {},
    }
    print(len(index.texts), "unique exposure checks", flush=True)
    timing = defaultdict(list)
    rejects = Counter()
    from reasoning_evidence_holds import Example

    for n in (2, 3, 4):
        body = " ".join(f"A child counted {i + 1} birds." for i in range(n))
        run(
            Example(0, body + " How many birds did the children count in total?", "warmup", "unscored"),
            controls,
            timing,
            rejects,
        )
    for name, load in (("mathwell", mathwell), ("umwp", umwp)):
        result = study(name, load(), index, controls)
        ret["tests"][name] = result
        print(name, result["labels"], result["previous_exposure"], result["timing"], flush=True)
        print(
            {
                k: dict(v)
                for k, v in result["summary"]["prior_different" if name == "mathwell" else "all"].items()
            },
            flush=True,
        )
    return ret


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "evidence_external.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(), indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
