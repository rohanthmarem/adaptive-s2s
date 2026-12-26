import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from inkling_duplex.reasoning import plan_reasoning

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/reasoning"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_hashes():
    return {p.name: digest(p) for p in sorted((ROOT / "src/inkling_duplex").glob("reasoning*.py"))}


def answer_key(reply):
    text = reply.lower().strip().rstrip(".")
    if m := re.match(r"^(yes|no)\b", text):
        return m[1]
    return re.sub(r"^(?:that's|it's|the gap is) ", "", text)


def outcome(plan, expected):
    if plan is None:
        return "fallback" if expected is None else "abstained"
    if expected is None:
        return "false_" + plan.action
    if plan.action == "clarify":
        return "clarified" if expected == "clarify" else "unexpected_clarification"
    return "correct" if answer_key(plan.direct_reply) == expected else "wrong"


def describe_us(samples):
    values = sorted(samples)
    return {
        "n": len(values),
        "median_us": round(median(values) / 1000, 3),
        "p95_us": round(values[math.ceil(len(values) * 0.95) - 1] / 1000, 3),
    }


def benchmark(cases, rounds, planner=plan_reasoning):
    if rounds <= 0:
        raise ValueError("Use a positive number of rounds")
    calls = [(text, kwargs, planner(text, **kwargs)) for text, kwargs in cases]
    generator = random.Random(711)
    samples = defaultdict(list)
    for _ in range(rounds):
        generator.shuffle(calls)
        for text, kwargs, reference in calls:
            start = perf_counter_ns()
            actual = planner(text, **kwargs)
            elapsed = perf_counter_ns() - start
            if reference != actual:
                raise RuntimeError("Nondeterministic plan")
            samples[actual.action if actual else "fallback"].append(elapsed)
    return {action: describe_us(values) for action, values in sorted(samples.items())}


def development(rounds):
    path = EXPERIMENT / "development.json"
    cases = json.loads(path.read_text())
    scores = defaultdict(Counter)
    errors = []
    for index, (text, expected) in enumerate(cases, 1):
        plan = plan_reasoning(text)
        result = outcome(plan, expected)
        kind = "control" if expected is None else "ambiguous" if expected == "clarify" else "answerable"
        scores[kind][result] += 1
        if result not in ("correct", "clarified", "fallback"):
            errors.append({"row": index, "result": result, "reply": plan.direct_reply if plan else None})
    return {
        "source": source_hashes(),
        "data": digest(path),
        "n": len(cases),
        "scores": scores,
        "errors": errors,
        "timing": benchmark([(text, {}) for text, _ in cases], rounds),
    }


def main():
    parser = argparse.ArgumentParser(description="Replay standalone spoken questions on CPU.")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = development(args.rounds)
    rendered = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
