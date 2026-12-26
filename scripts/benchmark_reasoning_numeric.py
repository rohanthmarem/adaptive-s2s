import argparse
import json
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import EXPERIMENT, describe_us, digest, source_hashes
from reasoning_numeric_references import (
    LABELS,
    PROTOCOL,
    clinc,
    counterfactuals,
    plural,
    timers,
)

from inkling_duplex.reasoning import Expression, _interpret
from inkling_duplex.reasoning_learned import plan_reasoning
from inkling_duplex.reasoning_numeric import parse_numeric, plan_numeric
from inkling_duplex.reasoning_quantity import Unsupported

VALUE = re.compile(r"(?:^that's | is )(about )?((?:minus )?\d+(?:\.\d+)?)(?: ([a-z ]+))?\.$", re.IGNORECASE)
NAMES = {
    "+": "plus",
    "-": "minus",
    "*": "times",
    "/": "divided by",
    "add": "plus",
    "subtract": "minus",
    "multiply": "times",
    "divide": "divided by",
}
ARMS = ("frozen", "numeric", "frozen_then_numeric", "numeric_exact")
CONTROLS = {"control", "out_of_scope"}


def run_arm(arm, text, **kwargs):
    if arm in ("frozen", "frozen_then_numeric"):
        answer = plan_reasoning(text, **kwargs)
        if answer or arm == "frozen":
            return "frozen", answer
    answer = plan_numeric(text, **kwargs)
    if arm == "numeric_exact" and answer and " about " in answer.direct_reply:
        answer = None
    return "numeric", answer


def actual_units(unit):
    if not unit:
        return {""}
    if unit in ("Fahrenheit", "Celsius"):
        return {"degree " + unit.lower(), "degrees " + unit.lower()}
    if unit == "Kelvin":
        return {"kelvin", "kelvins"}
    return {unit, plural(unit)}


def matches(gold, unit, reply):
    if gold is None or (m := VALUE.search(reply.lower())) is None:
        return False
    if (m[3] or "") not in actual_units(unit):
        return False
    value = Fraction(m[2].replace("minus ", "-"))
    if m[1]:
        return value == round(gold, 4) and abs(value - gold) <= abs(gold) / 1000
    return value == gold


def unit_key(unit):
    return unit.singular.removeprefix("degree ").replace("kelvin", "Kelvin")


def signature(source, text):
    try:
        if source == "frozen":
            request, _, _ = _interpret(text)
            if isinstance(request, tuple):
                program, _ = request
                if (
                    len(program.facts) != 2
                    or len(program.left) != 3
                    or program.left[:2] != (0, 1)
                    or program.relation
                ):
                    return ()
                a, b = program.facts
                op, dest = program.left[-1], program.requested
            else:
                e = request.expression
                if not isinstance(e, Expression):
                    return ()
                op, a, b, dest = e.op, e.left, e.right, request.requested
        else:
            e = parse_numeric(text)
            op, a, b, dest = e.operation, e.first, e.second, e.target
        if dest and not b:
            return ("convert", a.value, unit_key(a.unit), unit_key(dest))
        if op in NAMES and b and a.unit.domain == b.unit.domain == "arithmetic":
            return (NAMES[op], a.value, b.value)
    except Unsupported:
        pass
    return ()


def grade(trial, source, plan):
    if plan is None:
        return "deferred"
    if plan.action == "clarify":
        return "clarified"
    if trial.gold is None:
        return "unexpected"
    same = matches(trial.gold, trial.unit, plan.direct_reply)
    if trial.slots and signature(source, trial.text) != trial.slots:
        return "lucky_scalar" if same else "wrong_slots"
    return "correct" if same else "wrong_output"


def categories(t):
    if t.kind in CONTROLS:
        return ("non_target", t.kind)
    common = ("target", t.kind, t.intent)
    return (*common, "numeric_gold") if t.gold is not None else (*common, "no_unique_numeric_target")


def count(c, label):
    c["n"] += 1
    if label not in ("deferred", "clarified"):
        c["answered"] += 1
        c["scalar_correct"] += label in ("correct", "lucky_scalar")
    c[label] += 1


def compare(trials, before, after):
    clusters = defaultdict(list)
    changes = Counter()
    for r, a, b in zip(trials, before, after, strict=True):
        if r.kind in CONTROLS:
            continue
        gain = int(b == "correct") - int(a == "correct")
        changes["gain"] += gain == 1
        changes["loss"] += gain == -1
        if r.cluster is not None:
            clusters[r.cluster].append(gain)
    if clusters:
        rng = random.Random(2161542)
        units = list(clusters.values())
        samples = []
        for _ in range(4000):
            drawn = rng.choices(units, k=len(units))
            samples.append(100 * sum(map(sum, drawn)) / sum(map(len, drawn)))
        samples.sort()
        changes["speaker_bootstrap_pp_95"] = [round(samples[i], 2) for i in (99, 3899)]
    return changes


def evaluate(trials, oracle=False):
    results = {}
    arms = ARMS if not oracle else ("numeric",)
    labels = {}
    for arm in arms:
        counts = defaultdict(Counter)
        failures = defaultdict(list)
        speakers = defaultdict(Counter)
        values = defaultdict(list)
        observed = []
        for r in trials:
            kwargs = {"alternatives": [r.reference]} if oracle else {}
            start = perf_counter_ns()
            source, plan = run_arm(arm, r.text, **kwargs)
            elapsed = perf_counter_ns() - start
            label = grade(r, source, plan)
            for group in categories(r):
                count(counts[group], label)
            values["non_target" if r.kind in CONTROLS else "target"].append(elapsed)
            if r.cluster is not None and r.kind not in CONTROLS:
                count(speakers[r.cluster], label)
            if label not in ("correct", "deferred", "clarified"):
                failures[label].append((r.kind, r.index))
            observed.append(label)
        results[arm] = {
            "groups": counts,
            "errors": failures,
            "by_anonymous_speaker": speakers,
            "timing": {k: describe_us(v) for k, v in values.items()},
        }
        labels[arm] = observed
    if not oracle:
        results["paired"] = {k: compare(trials, labels["frozen"], labels[k]) for k in arms[1:]}
    return results, labels


def changed_program(trials):
    groups = defaultdict(lambda: defaultdict(Counter))
    for name, r, alt in counterfactuals(trials):
        if r.gold == alt.gold or alt.gold is None:
            raise ValueError("Ineffective intervention")
        for arm in ARMS:
            a = grade(r, *run_arm(arm, r.text))
            b = grade(alt, *run_arm(arm, alt.text))
            c = groups[name][arm]
            c["pairs"] += 1
            c["original_correct"] += a == "correct"
            c["changed_correct"] += b == "correct"
            c["both_correct"] += a == b == "correct"
            c["paired_error"] += bool({a, b} - {"correct", "deferred", "clarified"})
    return groups


def challenge(trials):
    results = defaultdict(lambda: defaultdict(Counter))
    for r in trials:
        if r.gold is None:
            continue
        for kind, text, kwargs in (
            ("quote", "Please read this out loud. " + r.text, {}),
            ("correction", r.text + " no sorry I meant three", {}),
            ("extra", "My first number was 39. " + r.text, {}),
            ("condition", r.text + " if I get a discount", {}),
            ("partial", r.text, {"final": False}),
            ("uncertain", r.text, {"uncertain": True}),
            ("competing_hypothesis", r.text, {"alternatives": ["what is 213 plus 906"]}),
        ):
            for arm in ARMS:
                _, plan = run_arm(arm, text, **kwargs)
                c = results[kind][arm]
                c["n"] += 1
                c[plan.action if plan else "fallback"] += 1
    return results


def transitions(trials, clean, noisy):
    out = defaultdict(Counter)
    for arm in ARMS:
        for r, a, b in zip(trials, clean[arm], noisy[arm], strict=True):
            if r.kind in CONTROLS:
                continue
            out[arm][a + "_to_" + b] += 1
    return out


def input_errors(trials, observed):
    errors = []
    for r, label in zip(trials, observed, strict=True):
        if label not in {"wrong_slots", "lucky_scalar", "wrong_output", "unexpected"}:
            continue
        errors.append(
            {
                "index": r.index,
                "kind": r.kind,
                "reference": list(map(str, r.slots)),
                "recognized": list(map(str, signature("numeric", r.text))),
                "label": label,
            }
        )
    return errors


def benchmark(*, replay=False):
    labels = json.loads(LABELS.read_text())
    source = source_hashes()
    if labels["protocol"] != digest(PROTOCOL):
        raise ValueError("Changed protocol")
    if not replay and labels["parser_sha256"] != source["reasoning_numeric.py"]:
        raise ValueError("Parser changed. Use --replay for a separate post-freeze evaluation.")
    info = {
        "reference_parser_freeze" if replay else "parser_freeze": labels["parser_freeze"],
        "post_freeze_replay": replay,
        "labels": digest(LABELS),
        "source": source,
        "protocol": digest(PROTOCOL),
        "metric": "correct_value_and_unit_and_when_available_exact_task_slots",
        "eligibility": "retain_all_target_intents_including_unmarked_volumes_and_method_questions",
        "timing": "single_pass_warm_cpu_wall_time_excluding_scoring",
        "display_precision": "four_decimal_places_if_marked_about_relative_error_le_0.001",
        "speaker_bootstrap": {
            "replicates": 4000,
            "seed": 2161542,
            "unit": "speaker",
            "denominator": "all_target_intents",
        },
        "timers": {},
    }
    streams = timers()
    intent = list(clinc())
    for t in ["what is two plus three", "A stranger has four dogs and nine cats. How many in all?", "hello"]:
        for arm in ARMS:
            run_arm(arm, t)
    classifications = {}
    for name, v in streams.items():
        info["timers"][name], classifications[name] = evaluate(v)
    actual = streams["asr_transcription"]
    info["timers"]["oracle_using_ground_truth_alternative"], _ = evaluate(actual, True)
    info["timers"]["clean_to_asr"] = transitions(
        actual, classifications["formatted_transcription"], classifications["asr_transcription"]
    )
    info["timers"]["numeric_input_errors"] = input_errors(
        actual, classifications["asr_transcription"]["numeric"]
    )
    info["timers"]["changes"] = changed_program(streams["transcription"])
    info["timers"]["adversaries"] = challenge(streams["transcription"])
    info["clinc"], _ = evaluate(intent)
    info["clinc"]["adversaries"] = challenge(intent)
    return info


def evaluation_path(name, replay, requested):
    frozen = EXPERIMENT / f"{name}_external.json"
    path = requested or (EXPERIMENT / f"{name}_replay.json" if replay else frozen)
    if replay and path.resolve() == frozen.resolve():
        raise ValueError("Cannot overwrite frozen results with a replay")
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    path = evaluation_path("numeric", args.replay, args.output)
    result = benchmark(replay=args.replay)
    path.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    for name, report in {**result["timers"], "clinc": result["clinc"]}.items():
        for arm in ARMS:
            if arm in report and "groups" in report[arm]:
                print(
                    name,
                    arm,
                    report[arm]["groups"]["target"],
                    report[arm]["groups"]["non_target"],
                    report[arm]["timing"]["target"],
                )
        if "paired" in report:
            print(report["paired"])
    print(result["timers"]["changes"])


if __name__ == "__main__":
    main()
