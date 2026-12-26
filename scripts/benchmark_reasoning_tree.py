import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns
from urllib.request import urlopen

from benchmark_reasoning import EXPERIMENT, ROOT, describe_us, digest, source_hashes
from benchmark_reasoning_roles import planners as role_planners
from benchmark_reasoning_roles import structural
from reasoning_external import PROTOCOL as EXTERNAL
from reasoning_external import external_score, pinned_json, scalar, spoken_split
from reasoning_semantic_benchmark import development_panels, structure_panels
from train_reasoning_tree import FIT, MODEL, PROTOCOL, asdiv, group, training_rows

from inkling_duplex.reasoning_learned import plan_reasoning
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_review import (
    inspect_arithmetic,
    review_model,
)
from inkling_duplex.reasoning_tree import (
    _SMALL,
    _TOKEN,
    aligned_formula,
    execute,
    parse_story,
)

FREEZE = "e75a7c283eb4305ab0ce88ace8251e583d46ef24"
SOURCES = json.loads(PROTOCOL.read_text())["test_sources"]
UNSCORED = object()


@dataclass(frozen=True)
class Record:
    text: str
    answer: Fraction | None
    formula: str = ""
    body: str = ""


def fetch(name):
    spec = SOURCES[name]
    with urlopen(spec["url"], timeout=10) as response:
        raw = response.read(spec["bytes"] + 1)
    if len(raw) != spec["bytes"] or sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError("Unexpected test version")
    return raw


def source(name):
    spec = SOURCES[name]
    raw = fetch(name)
    if name == "cogcomp":
        rows = [
            Record(r["sQuestion"], Fraction(str(r["lSolutions"][0])), r["lEquations"][0].split("=")[-1])
            for r in json.loads(raw)
        ]
    elif name == "gsm8k":
        rows = []
        for line in raw.splitlines():
            row = json.loads(line)
            answer = row["answer"].split("####")[-1].replace(",", "").strip()
            rows.append(Record(row["question"], Fraction(answer)))
    else:
        raise ValueError(name)
    if len(rows) != spec["rows"]:
        raise ValueError("Missing test rows")
    return rows


def final_number(text):
    return scalar(text.rsplit("####", 1)[-1].strip().replace(",", ""))


def diagnostics(audit):
    d = EXTERNAL["svamp"]
    raw = pinned_json(f"https://raw.githubusercontent.com/arkilpatel/SVAMP/{d['revision']}/SVAMP.json", d)
    yield (
        "svamp",
        [
            Record(
                r["Body"].strip() + " " + r["Question"].strip(),
                Fraction(str(r["Answer"])),
                r["Equation"],
                r["Body"].strip(),
            )
            for r in raw
        ],
    )
    for split in ("single_step_reasoning", "multi_step_reasoning"):
        rows, _ = spoken_split(split, EXTERNAL["spoken_mqa"])
        old = json.loads((EXPERIMENT / "role_external.json").read_text())["splits"][split]
        if sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest() != old["sha256"]:
            raise ValueError("Spoken-MQA transcript cache changed")
        if split == "multi_step_reasoning":
            ref = [json.loads(s) for s in fetch("gsm8k").splitlines()]
            contents = {(r["question"].strip(), r["answer"].strip()) for r in ref}
            audit["identical_gsm8k_question_and_solution"] = sum(
                (t.strip(), a[0].strip()) in contents for t, a in rows
            )
            clean = [
                (text, [a.rsplit("####", 1)[-1].strip().replace(",", "") for a in answers])
                for text, answers in rows
            ]
            audit["previously_non_numeric"] = sum(
                all(scalar(a) is None for a in answers) for _, answers in rows
            )
            audit["rescored_role_model"] = {k: external_score(clean, p) for k, p in role_planners().items()}
        values = []
        for text, answers in rows:
            labels = {v for a in answers if (v := final_number(a)) is not None}
            values.append(Record(text, next(iter(labels)) if len(labels) == 1 else None))
        yield split, values


def shingles(text):
    words = tuple(
        "#" if w[:1].isdigit() or w in _SMALL else w
        for w in _TOKEN.findall(text.lower())
        if w not in {",", ".", "?"}
    )
    return set(zip(words, words[1:], words[2:], strict=False))


class Overlap:
    def __init__(self, texts):
        self.references = [shingles(t) for t in texts]
        self.texts = {t.strip() for t in texts}
        self.groups = set()
        for t in texts:
            try:
                self.groups.add(group(parse_story(t)))
            except Unsupported:
                continue
        self.index = defaultdict(set)
        for i, row in enumerate(self.references):
            for triple in row:
                self.index[triple].add(i)

    def kind(self, text, p):
        if p and group(p) in self.groups:
            return "same_template"
        row = shingles(text)
        nearby = Counter(i for triple in row for i in self.index.get(triple, ()))
        if any(common * 3 >= len(row) + len(self.references[i]) for i, common in nearby.items()):
            return "overlap"
        return "different"


def check_formula(record, p):
    if not p or not record.formula:
        return None
    try:
        alignment = aligned_formula(record.formula, p.values)
        if execute(alignment, p.values) == record.answer:
            return alignment
    except Unsupported:
        return None
    return None


def renumber(p):
    tokens = list(p.tokens)
    for i, number in zip(p.positions, (53, 7, 19, 3), strict=False):
        tokens[i] = str(number)
    changed = parse_story(" ".join(tokens))
    if changed.tokens != p.tokens:
        raise ValueError("Renumbering changed words")
    return changed


def render(p, values):
    words = list(p.tokens)
    for pos, value in zip(p.positions, values, strict=True):
        words[pos] = str(int(value)) if value.denominator == 1 else format(float(value), ".12g")
    return words


def reask(records):
    groups = defaultdict(list)
    for i, r in enumerate(records):
        try:
            p = parse_story(r.text)
        except Unsupported:
            continue
        if p.positions[-1] < p.query < len(p.tokens) and (tree := check_formula(r, p)):
            groups[p.tokens[: p.query]].append((i, p, tree))
    pairs = []
    for items in groups.values():
        for a, b in combinations(items, 2):
            if a[2] == b[2]:
                continue
            for values in (a[1].values, b[1].values):
                try:
                    expected = [execute(t, values) for _, _, t in (a, b)]
                except Unsupported:
                    continue
                if (
                    min(expected) < 0
                    or any(x.denominator != 1 for x in expected)
                    or expected[0] == expected[1]
                ):
                    continue
                texts = [" ".join(render(p, values)) for _, p, _ in (a, b)]
                if any(parse_story(t).values != values for t in texts):
                    raise ValueError("Question perturbation changed the operands")
                pairs.append((texts, expected))
                break
    model = review_model()
    arms = {k: m.predict for k, m in model.controls.items()}
    arms["factored"] = lambda p: model.factored.predict(p, 1)
    arms["direct"] = lambda p: model.factored.predict(p, 0)
    results = defaultdict(Counter)
    for texts, expected in pairs:
        inputs = [parse_story(t) for t in texts]
        guesses = {k: [attempt(predict, p) for p in inputs] for k, predict in arms.items()}
        guesses["risk_filtered"] = [inspect_arithmetic(t) for t in texts]
        for name, ys in guesses.items():
            stats = results[name]
            stats["pairs"] += 1
            if all(ys):
                stats["both_proposed"] += 1
                stats["changed_answer"] += ys[0].value != ys[1].value
                stats["both_correct"] += [y.value for y in ys] == expected
    return results


def attempt(predict, p):
    try:
        return predict(p)
    except Unsupported:
        return None


def record_score(rows, result, answer, expression):
    for stats in rows:
        stats["n"] += 1
        if result is None:
            continue
        stats["answered"] += 1
        value = result.value if hasattr(result, "value") else result
        stats["correct"] += value == answer
        stats["wrong_or_unscored"] += value != answer
        if expression and hasattr(result, "expression"):
            stats["aligned_attempted"] += 1
            stats["aligned_exact"] += result.expression == expression


def fresh_counts():
    return Counter(n=0, answered=0, correct=0, wrong_or_unscored=0)


def fraction_of(plan):
    if not plan or plan.action != "answer":
        return None
    value = scalar(plan.direct_reply)
    return UNSCORED if value is None else value


def body_changes(groups, records, outcomes):
    counts = defaultdict(Counter)
    for indices in groups.values():
        for i, j in combinations(indices, 2):
            if records[i].answer == records[j].answer:
                continue
            for name, answers in outcomes.items():
                a, b = answers[i], answers[j]
                row = counts[name]
                row["pairs"] += 1
                if a is not None and b is not None:
                    row["both_answered"] += 1
                    row["different_values"] += a != b
                    row["both_correct"] += a == records[i].answer and b == records[j].answer
    return counts


def evaluate(records, index, prior=None):
    model = review_model()
    raw = {k: m.predict for k, m in model.controls.items()}
    raw["direct"] = lambda p: model.factored.predict(p, 0)
    raw["factored"] = lambda p: model.factored.predict(p, 1)
    names = ["frozen_roles", *raw, "risk_filtered", "routed_shadow"]
    totals = {name: defaultdict(fresh_counts) for name in names}
    samples = defaultdict(list)
    rejects, overlap, checks, eligible = Counter(), Counter(), Counter(), Counter()
    groups = defaultdict(list)
    outcomes = defaultdict(list)
    wrong = []
    exposure = Counter()
    perturbations = Counter()
    for i, r in enumerate(records):
        if r.body:
            groups[r.body].append(i)
        start = perf_counter_ns()
        previous = fraction_of(plan_reasoning(r.text))
        samples["frozen_roles"].append(perf_counter_ns() - start)
        start = perf_counter_ns()
        proposal = inspect_arithmetic(r.text)
        duration = perf_counter_ns() - start
        samples["risk_filtered"].append(duration)
        samples["answered" if proposal else "deferred"].append(duration)
        try:
            p = parse_story(r.text)
        except Unsupported as exc:
            rejects[str(exc) or "number"] += 1
            p = None
        kind = index.kind(r.text, p)
        overlap[kind] += 1
        gold = check_formula(r, p)
        splits = ["all"]
        if kind == "different":
            splits.append("different")
        if prior:
            seen = "exact" if r.text.strip() in prior.texts else prior.kind(r.text, p)
            exposure[seen] += 1
            if kind == "different" and seen == "different":
                splits.append("no_prior_match")
        if p:
            splits.append("parseable")
            splits.append("arity_" + str(len(p.values)))
            eligible["has_question"] += p.query < len(p.tokens)
            eligible["operands_outside_question"] += p.query > p.positions[-1] and p.query < len(p.tokens)
            if p.query > p.positions[-1] and p.query < len(p.tokens):
                splits.append("question_ablation_matched")
            if gold:
                splits.append("aligned")
                eligible["reference_programs"] += 1
        guesses = {key: attempt(predict, p) if p else None for key, predict in raw.items()}
        guesses.update(
            frozen_roles=previous,
            risk_filtered=proposal,
            routed_shadow=previous if previous is not None else proposal,
        )
        if proposal and proposal.value != r.answer:
            wrong.append(i)
        if proposal:
            perturbations["proposals"] += 1
            noisy = inspect_arithmetic("A neighbor has 17 zebras. " + r.text)
            if noisy:
                perturbations["distractor_accepted"] += 1
                perturbations["distractor_wrong"] += noisy.value != r.answer
            perturbations["trailing_correction_accepted"] += (
                inspect_arithmetic(r.text + " Sorry, I meant 17.") is not None
            )
            perturbations["metalinguistic_accepted"] += (
                inspect_arithmetic("Please store this question for me. " + r.text) is not None
            )
            perturbations["question_removed_accepted"] += (
                inspect_arithmetic(" ".join(render(p, p.values)[: p.query])) is not None
            )
        if r.answer is None:
            eligible["no_unique_numeric_gold"] += 1
        for name, result in guesses.items():
            record_score([totals[name][s] for s in splits], result, r.answer, gold)
            outcomes[name].append(result.value if hasattr(result, "value") else result)
        if gold:
            replacement = renumber(p)
            try:
                counterfactual = execute(gold, replacement.values)
            except Unsupported:
                checks["new_zero_denominator"] += 1
                continue
            pred = attempt(raw["factored"], replacement)
            old = guesses["factored"]
            checks["renumbered"] += 1
            if pred and old:
                checks["both_returned"] += 1
                checks["unchanged_expression"] += pred.expression == old.expression
                checks["both_scalar_correct"] += old.value == r.answer and pred.value == counterfactual
    return {
        "rows": len(records),
        "labels": eligible,
        "unsupported": rejects,
        "training_overlap": overlap,
        "prior_exposure": exposure,
        "arms": totals,
        "proposal_perturbations": perturbations,
        "risk_filtered_wrong_rows": wrong,
        "changed_question": body_changes(groups, records, outcomes),
        "renumbered": checks,
        "timing": {k: describe_us(v) for k, v in samples.items() if v},
    }


def negative_controls():
    panels = development_panels() | structure_panels() | structural()
    groups = {name: [row[1] for row in rows if row[2] not in {"yes", "no"}] for name, rows in panels.items()}
    groups["phase4"] = [
        r["user_text"] for r in json.loads((ROOT / "out/decode/q2-real/controls.json").read_text())
    ]
    groups["whisper"] = [
        t
        for path in sorted((ROOT / "out/policy/checks/whisper").glob("SBC*.json"))
        for t in json.loads(path.read_text())["words"]
        if t.strip()
    ]
    if len(groups["phase4"]) != 110 or not groups["whisper"]:
        raise ValueError("Missing control input")
    return {
        name: {"n": len(rows), "proposals": [i for i, x in enumerate(rows) if inspect_arithmetic(x)]}
        for name, rows in groups.items()
        if rows
    }


def evaluate_all(args):
    fit = json.loads(FIT.read_text())
    if digest(MODEL) != fit["model"] or digest(PROTOCOL) != fit["protocol"]:
        raise ValueError("Wrong evaluation inputs")
    data, _ = training_rows()
    if len(data["training"]) != fit["training"]:
        raise ValueError("Wrong training partition")
    index = Overlap([r.text for r in data["training"]])
    report = {
        "freeze": FREEZE,
        "model": digest(MODEL),
        "protocol": digest(PROTOCOL),
        "source": source_hashes(),
        "screens": negative_controls(),
        "tests": {},
    }
    print(report["screens"], flush=True)
    audit = {}
    prior_data = dict(diagnostics(audit))
    report["reference_audit"] = audit
    texts = [r.text for items in prior_data.values() for r in items] + [t for t, _, _ in asdiv()]
    prior = Overlap(texts)
    datasets = prior_data.items() if args.diagnostics else ((key, source(key)) for key in SOURCES)
    for key, rows in datasets:
        result = evaluate(rows, index, None if args.diagnostics else prior)
        if key == "svamp":
            result["matched_renumbered_question_change"] = reask(rows)
        report["tests"][key] = result
        print(
            key,
            result["training_overlap"],
            {k: (v["all"]["correct"], v["all"]["answered"]) for k, v in result["arms"].items()},
            flush=True,
        )
        print(result["timing"], result["renumbered"], result["changed_question"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate_all(args), sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
