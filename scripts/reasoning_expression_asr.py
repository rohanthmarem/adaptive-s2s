import argparse
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import EXPERIMENT, describe_us, digest, source_hashes
from benchmark_reasoning_confusions import SPEC, fetch
from benchmark_reasoning_numeric import NAMES, count, grade, matches, unit_key
from reasoning_numeric_references import PUBLIC, labeled_question

from inkling_duplex.reasoning_expression import parse_expression, plan_expression
from inkling_duplex.reasoning_numeric import plan_numeric
from inkling_duplex.reasoning_quantity import Quantity


def chart_label(t, p):
    if p is None:
        return "deferred"
    if p.action != "answer":
        return "clarified"
    if t.gold is None:
        return "unexpected"
    program = parse_expression(t.text)
    if not all(isinstance(q, Quantity) for q in program.args):
        return "unexpected_composition"
    a = program.args[0]
    if program.op == "convert":
        slots = ("convert", a.value, unit_key(a.unit), unit_key(program.target))
    elif program.op in NAMES and all(q.unit.domain == "arithmetic" for q in program.args):
        slots = (NAMES[program.op], a.value, program.args[1].value)
    else:
        return "unexpected_operation"
    same = matches(t.gold, t.unit, p.direct_reply)
    if slots != t.slots:
        return "lucky_scalar" if same else "wrong_slots"
    return "correct" if same else "wrong_output"


def evaluate(rows):
    scores = defaultdict(lambda: defaultdict(Counter))
    timing = defaultdict(list)
    transitions = Counter()
    for i, r in enumerate(rows):
        reference = r["formatted_transcription"]
        for channel, key in (("clean", "formatted_transcription"), ("one_best", "asr_transcription")):
            t = labeled_question(i, r[key], ast.literal_eval(r["semantics"]))
            kind = "control" if t.kind == "control" else "target"
            a = grade(t, "numeric", plan_numeric(t.text))
            start = perf_counter_ns()
            p = plan_expression(t.text)
            timing[channel].append(perf_counter_ns() - start)
            b = chart_label(t, p)
            count(scores[channel + "_numeric"][kind], a)
            count(scores[channel + "_expression"][kind], b)
            if channel == "one_best":
                transitions[a + "_to_" + b] += 1
                oracle = plan_expression(t.text, alternatives=[reference])
                count(scores["expression_gold_alternative_oracle"][kind], chart_label(t, oracle))
    return {
        "metrics": scores,
        "transitions": transitions,
        "timing_us": {k: describe_us(v) for k, v in timing.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", required=True)
    args = p.parse_args()
    report = {
        "source": source_hashes(),
        "script": digest(Path(__file__)),
        "retired_not_independent": True,
        "published_single_best_only": True,
    }
    if args.fetch:
        for name, part in (("train_real", SPEC["source"]), ("test_real", PUBLIC["timers"])):
            result = evaluate(fetch(part))
            report[name] = result
            print(name, result["metrics"], result["transitions"])
    (EXPERIMENT / "expression_asr.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
