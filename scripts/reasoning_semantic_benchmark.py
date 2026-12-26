import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_reasoning import EXPERIMENT, benchmark, digest, source_hashes
from reasoning_challenge import CONTROLS, contrast_cases, verdict

from inkling_duplex.reasoning import ReasoningPlan, _parse, plan_reasoning
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_semantic import analyze


def previous(text):
    try:
        question, binary = _parse(text)
        result = question.solve(binary)
        return None if binary and result.action == "clarify" else result
    except Unsupported:
        return None


def semantic(text):
    trace = analyze(text)
    if result := trace.conclusion:
        return ReasoningPlan("answer", result.phrase(trace.binary_only), result.domain)
    return None


def planners():
    return {"previous": previous, "semantic": semantic, "combined": plan_reasoning}


def development_panels():
    released = EXPERIMENT.parent / "encoder_v6" / "blind"
    previous_run = json.loads((released / "frozen_02.json").read_text())
    if digest(released / "second.json") != previous_run["sha"]:
        raise ValueError("The released panel changed")
    second = json.loads((released / "second.json").read_text())
    for row, saved in zip(second, previous_run["responses"], strict=True):
        result = previous(row[1])
        if (
            row != [saved["family"], saved["text"], saved["expected"]]
            or (result.direct_reply if result else "") != saved["reply"]
        ):
            raise ValueError("Previous arm differs from its actual freeze")
    contrast = [(c.domain, c.text, c.expected) for c in contrast_cases()]
    contrast += [
        ("abstain", t, "abstain") for group in json.loads(CONTROLS.read_text()).values() for t in group
    ]
    return {
        "released_1": json.loads((released / "comparisons.json").read_text()),
        "released_2": second,
        "contrast": contrast,
    }


def structure_panels():
    data = json.loads((EXPERIMENT / "structure.json").read_text())
    seen = set()
    panels = {}
    for split in ("new_surface_forms", "new_operator_compositions"):
        cases = []
        for key, domain, first, a, b, template in data[split]:
            if key in seen or first not in ("yes", "no") or a == b or template.count("{}") != 1:
                raise ValueError("Invalid structural pair")
            seen.add(key)
            cases.extend(
                (
                    (domain, template.format(a), first),
                    (domain, template.format(b), "no" if first == "yes" else "yes"),
                )
            )
        panels[split] = cases
    panels["scope_controls"] = [
        (family, q, "abstain") for family, items in data["controls"].items() for q in items
    ]
    return panels


def arm_scores(rows, planner):
    counts = Counter()
    groups = defaultdict(list)
    wrong, triggers = [], []
    for i, (family, text, expected) in enumerate(rows):
        result = planner(text)
        direct = result is not None and result.action == "answer"
        actual = verdict(result.direct_reply) if direct else "fallback"
        if expected not in ("yes", "no"):
            counts[family] += 1
            if result is not None:
                triggers.append(i)
            continue
        counts["answerable"] += 1
        counts["direct"] += direct
        counts["correct"] += actual == expected
        groups[family].append((expected, actual))
        if direct and actual != expected:
            wrong.append(i)
    families = {}
    for domain, results in groups.items():
        pairs = list(zip(results[::2], results[1::2], strict=True))
        if any({e for e, _ in pair} != {"yes", "no"} for pair in pairs):
            raise ValueError("Expected balanced counterfactual pairs")
        families[domain] = {
            "pairs": len(pairs),
            "pairs_correct": sum(all(e == v for e, v in pair) for pair in pairs),
            "answered": sum(v != "fallback" for _, v in results),
            "correct": sum(e == v for e, v in results),
        }
    return {
        **counts,
        "pairs": sum(d["pairs"] for d in families.values()),
        "pairs_correct": sum(d["pairs_correct"] for d in families.values()),
        "wrong_rows": wrong,
        "triggered_controls": triggers,
        "families": families,
    }


def insertion_screen(rows):
    attempted, triggered = Counter(), Counter()
    for _, text, expected in rows:
        if expected not in ("yes", "no"):
            continue
        plan = plan_reasoning(text)
        if not plan or plan.action != "answer":
            continue
        words = text.split()
        for modifier in (
            "not",
            "actually",
            "tomorrow",
            "except",
            "roughly",
            "usually",
            "unless",
            "forget",
            "ignore",
            "wait",
        ):
            for i in range(len(words) + 1):
                q = " ".join([*words[:i], modifier, *words[i:]])
                attempted[modifier] += 1
                if plan_reasoning(q):
                    triggered[modifier] += 1
    return {"cases": sum(attempted.values()), "by_word": attempted, "triggers": triggered}


def compare(rows, rounds):
    report = {}
    for arm, planner in planners().items():
        report[arm] = arm_scores(rows, planner)
        report[arm]["timing"] = benchmark([(t, {}) for _, t, _ in rows], rounds, planner)
    report["analysis"] = Counter(analyze(text).reason for _, text, _ in rows)
    report["disagreements"] = [
        i
        for i, (_, text, _) in enumerate(rows)
        if (a := previous(text))
        and (b := semantic(text))
        and a.action == "answer"
        and verdict(a.direct_reply) != verdict(b.direct_reply)
    ]
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Compare the previous, compositional and combined arms on released development data."
    )
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"source": source_hashes(), "panels": {}}
    for key, rows in development_panels().items():
        report["panels"][key] = compare(rows, args.rounds)
        report["panels"][key]["modifier_screen"] = insertion_screen(rows)
    report["structure_sha256"] = digest(EXPERIMENT / "structure.json")
    report["held_out"] = {key: compare(rows, args.rounds) for key, rows in structure_panels().items()}
    rendered = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
