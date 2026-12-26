import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns

from benchmark_reasoning import EXPERIMENT, describe_us, digest, source_hashes
from benchmark_reasoning_numeric import matches
from reasoning_expression_holds import LABELS, PROTOCOL, SPEC, labeled, masked, records
from reasoning_numeric_references import Trial, clean_test_csv, clinc, timers

from inkling_duplex.reasoning import plan_reasoning
from inkling_duplex.reasoning_expression import plan_expression
from inkling_duplex.reasoning_numeric import plan_numeric

LABEL_SHA = "5e7419baf66c78bb5b4241a782cdeb44afcdfbe6ea6688fb7bb48d4f691ac99e"
DIRECT, NUMERIC, BASE, CHART, UNION = SPEC["comparisons"]
ARMS = {
    DIRECT: (plan_reasoning,),
    NUMERIC: (plan_numeric,),
    BASE: (plan_reasoning, plan_numeric),
    CHART: (plan_expression,),
    UNION: (plan_reasoning, plan_numeric, plan_expression),
}


def predict(arm, text, **kwargs):
    for fn in ARMS[arm]:
        result = fn(text, **kwargs)
        if result is not None:
            return result
    return None


def grade(t, plan):
    if not plan:
        return "deferred"
    if t.kind == "control":
        return "control_" + plan.action
    if plan.action != "answer":
        return "clarified"
    if t.gold is None:
        return "unsupported_answer"
    if not plan.direct_reply.endswith("."):
        return "invalid_format"
    return "correct" if matches(t.gold, t.unit, plan.direct_reply) else "wrong_output"


def tally(group, label):
    group["n"] += 1
    group[label] += 1
    if label in ("invalid_format", "unsupported_answer", "wrong_output", "correct", "control_answer"):
        group["answered"] += 1


@dataclass
class Prediction:
    source: str
    trial: Trial
    form: str
    labels: dict[str, str]


def paired(items):
    clustered = defaultdict(Counter)
    aggregate = Counter()
    for p in items:
        old = p.labels[BASE] == "correct"
        new = p.labels[UNION] == "correct"
        for c in (aggregate, clustered[p.form]):
            c.update(n=1, base=old, union=new, gain=new and not old, loss=old and not new)
    clusters = list(clustered.values())
    if not clusters:
        return {}
    seed = SPEC["bootstrap"]["seed"]
    n = SPEC["bootstrap"]["replicates"]
    rng = random.Random(seed)
    interval = []
    counts = [(c["gain"] - c["loss"], c["n"]) for c in clusters]
    for _ in range(n):
        draw = rng.choices(counts, k=len(counts))
        gain, size = map(sum, zip(*draw, strict=True))
        interval.append(100 * gain / size)
    interval.sort()
    return {
        "counts": aggregate,
        "masked_forms": len(clusters),
        "forms_with_gains": sum(c["gain"] > 0 for c in clusters),
        "macro_accuracy_pct": {
            k: round(100 * fmean(c[k] / c["n"] for c in clusters), 4) for k in ("base", "union")
        },
        "pooled_delta_pp": round(100 * (aggregate["union"] - aggregate["base"]) / aggregate["n"], 4),
        "cluster_bootstrap_pp_95": [round(interval[i], 4) for i in (n // 40 - 1, n - 1 - n // 40)],
    }


def arm_counts(items):
    counts = defaultdict(Counter)
    for p in items:
        for arm, label in p.labels.items():
            tally(counts[arm], label)
    return counts


def report(items):
    return {"counts": arm_counts(items), "paired": paired(items)}


def interventions(seed=46853, rounds=32):
    sampler = random.Random(seed)
    for _ in range(rounds):
        a, b, c = sampler.sample(range(2, 12), 3)
        yield (
            "scope",
            (
                (f"Calculate ({a} plus {b}) times {c}", (a + b) * c),
                (f"Calculate {a} plus ({b} times {c})", a + b * c),
            ),
        )
        yield (
            "operator",
            (
                (f"What is the product of {a} and the square of {b}?", a * b * b),
                (f"What is the sum of {a} and the square of {b}?", a + b * b),
            ),
        )
        yield (
            "order",
            (
                (f"Subtract the square of {a} from {b + 200}.", b + 200 - a * a),
                (f"Subtract {b + 200} from the square of {a}.", a * a - b - 200),
            ),
        )
        yield (
            "same_output",
            (
                (f"What is {a} plus ({b} times 1)?", a + b),
                (f"What is ({a} plus {b}) times 1?", a + b),
            ),
        )


def contrasts():
    result = defaultdict(lambda: defaultdict(Counter))
    for kind, rows in interventions():
        if (rows[0][1] == rows[1][1]) != (kind == "same_output"):
            raise ValueError("Invalid pair")
        (first, _), (second, _) = rows
        for arm in ARMS:
            counts = result[kind][arm]
            labels = [
                grade(Trial(0, t, "calculator", "number", Fraction(goal)), predict(arm, t))
                for t, goal in rows
            ]
            counts["pairs"] += 1
            counts["both_correct"] += all(x == "correct" for x in labels)
            counts["wrong_responses"] += sum(x not in ("deferred", "clarified", "correct") for x in labels)
            competing = predict(arm, first, alternatives=[second])
            counts["direct_on_disagreement"] += bool(competing and competing.action == "answer")
            if kind in ("same_output", "scope"):
                ambiguous = first.replace("(", "").replace(")", "")
                unsupported = predict(arm, ambiguous)
                counts["direct_on_unmarked_scope"] += bool(unsupported and unsupported.action == "answer")
    return result


def controls(items):
    counts = defaultdict(lambda: defaultdict(Counter))
    for row in items:
        t = row.trial.text
        for variant, text, kwargs in (
            ("decline", "Do not answer this question. " + t, {}),
            ("repair", t + " wait sorry I meant something else", {}),
            ("new_number", t + " unless the fee is 25 dollars", {}),
            ("partial", t, {"final": False}),
            ("uncertain", t, {"uncertain": True}),
            ("competing", t, {"alternatives": ["What is 918 plus 395?"]}),
        ):
            for arm in (BASE, CHART, UNION):
                p = predict(arm, text, **kwargs)
                counts[variant][arm][p.action if p else "fallback"] += 1
    return counts


def earlier_forms():
    known = {masked(t.text) for t in clinc() if t.kind not in ("control", "out_of_scope")}
    for trials in timers().values():
        known.update(masked(t.text) for t in trials if t.kind != "control")
    sources = json.loads((EXPERIMENT / "confusion_protocol.json").read_text())
    for part in ("source", "clean_only"):
        for row in clean_test_csv(sources[part]):
            for k in ("transcription", "formatted_transcription", "asr_transcription"):
                if row.get(k):
                    known.add(masked(row[k]))
    return known


def measure(annotations):
    timing = defaultdict(lambda: defaultdict(list))
    controls_by_source = defaultdict(lambda: defaultdict(Counter))
    targets = []
    issues = []
    order = list(ARMS)
    rand = random.Random(1168401)
    for arm in order:
        for t in ("what is 3 times 4", "what is the square root of 16", "hello there"):
            predict(arm, t)
    for source, split, rows in records():
        ann = annotations.get(f"{source}/{split}", {})
        for t in labeled(rows, source, split, ann):
            group = "controls" if t.kind == "control" else "targets"
            rand.shuffle(order)
            labels = {}
            for arm in order:
                start = perf_counter_ns()
                plan = predict(arm, t.text)
                timing[arm][group].append(perf_counter_ns() - start)
                labels[arm] = grade(t, plan)
                if group == "controls":
                    tally(controls_by_source[source][arm], labels[arm])
            if group == "targets":
                targets.append(Prediction(source, t, masked(t.text), labels))
            if any(v not in ("correct", "deferred", "clarified") for v in labels.values()):
                issues.append(
                    {"source": source, "split": split, "index": t.index, "kind": t.kind, "labels": labels}
                )
    costs = {arm: {k: describe_us(v) for k, v in strata.items()} for arm, strata in timing.items()}
    return targets, controls_by_source, issues, costs


def benchmark():
    if digest(LABELS) != LABEL_SHA:
        raise ValueError("Changed references")
    spec = json.loads(LABELS.read_text())
    hashes = source_hashes()
    if (
        digest(PROTOCOL) != spec["protocol_sha256"]
        or hashes["reasoning_expression.py"] != spec["parser_sha256"]
    ):
        raise ValueError("Changed parser or protocol")
    old = earlier_forms()
    targets, negative, issues, costs = measure(spec["annotations"])
    all_counts = {"all": report(targets)}
    for name in ("clinc", "slurp", "all"):
        population = [p for p in targets if p.source == name or name == "all"]
        if name != "all":
            all_counts[name] = report(population)
        novel = [p for p in population if p.form not in old]
        all_counts[name + "_masked_hold"] = report(novel)
    sections = {
        "single_scalar": [p for p in targets if p.trial.gold is not None],
        "other_target": [p for p in targets if p.trial.gold is None],
        "roots": [p for p in targets if p.trial.kind == "root"],
        "calculator": [p for p in targets if p.trial.intent == "calculator"],
        "measurement": [p for p in targets if p.trial.intent == "measurement_conversion"],
    }
    by_label = {name: arm_counts(items) for name, items in sections.items()}
    return {
        "reference": LABEL_SHA,
        "parser_freeze": spec["predictor_freeze"],
        "source": hashes,
        "protocol": digest(PROTOCOL),
        "benchmark": digest(Path(__file__)),
        "references": digest(Path(__file__).with_name("reasoning_expression_holds.py")),
        "timing_us": costs,
        "public": all_counts,
        "strata": by_label,
        "controls": negative,
        "previous_masked_forms": len(old),
        "matched_controls": controls(targets),
        "synthetic_interventions": contrasts(),
        "errors": issues,
        "gains": [
            [p.source, p.trial.reference, p.trial.index]
            for p in targets
            if p.labels[BASE] != "correct" and p.labels[UNION] == "correct"
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "expression_external.json")
    args = parser.parse_args()
    report = benchmark()
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for name, data in report["public"].items():
        print(name, data["paired"])
    print(report["timing_us"], len(report["errors"]))


if __name__ == "__main__":
    main()
