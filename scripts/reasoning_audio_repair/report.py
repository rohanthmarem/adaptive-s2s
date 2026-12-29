from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

from .common import PLAN, WORK, check_id, load, pin, require, seal, show
from .grading import build, ingest, unique_fields


def reviewers(identity, expected):
    require(pin(identity) == check_id(expected) and set(identity) == {"judge", "audit"}, "reviewer_binding")
    answer = PLAN["decoder"]["repository"].split("/")[-1].casefold()
    models, recipes = set(), {}
    for role, config in identity.items():
        require(set(config) == {"base_model", "recipe"} and type(config["base_model"]) is str, "reviewer_schema")
        base = config["base_model"].strip().casefold().split("/")[-1]
        require(base and answer not in base and base not in models, "shared_model")
        models.add(base)
        recipes[role] = check_id(config["recipe"])
    require(recipes["judge"] != recipes["audit"], "shared_reviewer")
    return recipes


def mean(values):
    return fsum(values) / len(values) if values else None


def quantile(sorted_values, q):
    position = (len(sorted_values) - 1) * q
    lower = int(position)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[min(lower + 1, len(sorted_values) - 1)] * weight


def paired(deltas):
    spec = PLAN["hypothesis"]["bootstrap"]
    generator = random.Random(spec["seed"])
    samples = sorted(mean(generator.choices(deltas, k=len(deltas))) for _ in range(spec["draws"]))
    low, high = [quantile(samples, q) for q in spec["interval"]]
    return {"tasks": len(deltas), "delta": mean(deltas), "interval": [low, high],
            "positive_evidence": low > 0, "wins": sum(d > 0 for d in deltas),
            "ties": deltas.count(0), "losses": sum(d < 0 for d in deltas)}


def metrics(verdict):
    raw = mean(verdict["met"])
    attempt = int(verdict["attempt"])
    exact = int(all(verdict["met"]))
    return {"ars": raw, "apr": exact, "attempt": attempt, "attempt_apr": attempt * exact, "utility": attempt * raw}


def compare(table, grouped, other, index=None):
    base = grouped["met"] if index is None else [grouped["met"][index]]
    require(len(base) == len(other["met"]), "sensitivity_width")
    table["responses"] += 1
    table["attempt_mismatches"] += int(grouped["attempt"] != other["attempt"])
    table["criteria"] += len(base)
    table["any_mismatch"] += int(base != other["met"])
    for first, second in zip(base, other["met"], strict=True):
        table[f"grouped_{int(first)}_other_{int(second)}"] += 1


def score_rows(answers, rubrics, mapping, grades):
    all_arms = {a: defaultdict(list) for a in PLAN["arms"]}
    independent, single = Counter(), Counter()
    controls = defaultdict(list)
    audit_deltas = defaultdict(list)
    for key in sorted(mapping):
        links = mapping[key]
        rows = {}
        for arm in PLAN["arms"]:
            output = answers[key][arm]["output"]
            item = links["main"][arm]
            if item is None:
                require(not output["text"].strip(), "missing_candidate")
                verdict = {"attempt": False, "met": [False] * len(rubrics[key])}
            else:
                verdict = grades["primary"][item]
            values = metrics(verdict)
            values.update(empty=int(item is None), truncated=int(output["reason"] == "limit"),
                          overflow=int(output["reason"] == "overflow"), tokens=len(output["tokens"]))
            for metric, value in values.items():
                all_arms[arm][metric].append(value)
            if arm in links["audit"]:
                audit = grades["audit"][links["audit"][arm]]
                isolated = grades["single"][links["single"][arm]]
                index = links["criterion"]
                compare(independent, verdict, audit)
                compare(single, verdict, isolated, index)
                independent["forced_zero"] += int(item is None)
                single["forced_zero"] += int(item is None)
                rows[arm] = {
                    "grouped": values["utility"],
                    "independent": metrics(audit)["utility"] if item is not None else 0,
                    "grouped_one": values["attempt"] * int(verdict["met"][index]),
                    "single": metrics(isolated)["utility"] if item is not None else 0,
                }
        if rows:
            for name, value in rows["asr_history"].items():
                audit_deltas[name].append(value - rows["asr_current"][name])
        for name, identifier in links["probes"].items():
            controls[name].append(metrics(grades["primary"][identifier]))

    def delta(view):
        past = all_arms[view + "_history"]["utility"]
        current = all_arms[view + "_current"]["utility"]
        return [a - b for a, b in zip(past, current, strict=True)]

    primary = paired(delta("asr"))
    reference = mean(delta("reference"))
    return {
        "primary": primary,
        "reference_delta": reference,
        "gain_difference": primary["delta"] - reference,
        "arms": {arm: {name: mean(values) for name, values in stats.items()} for arm, stats in all_arms.items()},
        "counts": {arm: {name: sum(stats[name]) for name in ("empty", "truncated", "overflow", "apr", "attempt")}
                   for arm, stats in all_arms.items()},
        "audit": {"masked_independent": dict(independent), "single_item": dict(single),
                  "tasks": len(audit_deltas["grouped"]),
                  "delta": {name: mean(values) for name, values in audit_deltas.items()}},
        "probe_means": {name: {metric: mean([r[metric] for r in rows]) for metric in rows[0]}
                        for name, rows in controls.items()},
    }


def contrast_bounds(value, known, total, radius=1):
    if known == 0:
        require(total > 0 and value is None, "empty_bound")
        return [-radius, radius]
    require(0 < known <= total and -radius <= value <= radius, "contrast_range")
    error = (total - known) * radius
    return [(value * known - error) / total, (value * known + error) / total]


def sensitivity(full, complete):
    known, total = complete["primary"]["tasks"], full["primary"]["tasks"]
    bounds = {}
    for name in full["arms"]["asr_current"]:
        limit = PLAN["decoder"]["new_tokens"] if name == "tokens" else 1
        contrasts = {}
        for view in ("asr", "reference"):
            arms = complete["arms"]
            contrasts[view] = arms[view + "_history"][name] - arms[view + "_current"][name]
        bounds[name] = {view: contrast_bounds(value, known, total, limit) for view, value in contrasts.items()}
        difference = contrasts["asr"] - contrasts["reference"]
        bounds[name]["gain_difference"] = contrast_bounds(difference, known, total, 2 * limit)
    audit = complete["audit"]
    return {"complete": complete, "full_mean_bounds": bounds,
            "audit_mean_bounds": {
                label: contrast_bounds(audit["delta"].get(label), audit["tasks"], full["audit"]["tasks"])
                for label in full["audit"]["delta"] if full["audit"]["tasks"]
            }}


def score(answers, rubrics, mapping, grades):
    full = score_rows(answers, rubrics, mapping, grades)
    complete = {key: row for key, row in mapping.items() if "absent_prior" not in row}
    if len(complete) != len(mapping):
        require(len(complete) + 1 == len(mapping) and complete, "unexpected_gap_count")
        full["history_sensitivity"] = sensitivity(full, score_rows(answers, rubrics, complete, grades))
    return full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-pin", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--reviewers", type=Path, required=True)
    parser.add_argument("--reviewer-pin", required=True)
    for field in ("primary", "audit", "single"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    identity = json.loads(args.reviewers.read_bytes(), object_pairs_hook=unique_fields)
    recipes = reviewers(identity, args.reviewer_pin)
    lock = load(WORK / "grading.json", "mapping", check_id(args.manifest))
    answers, truth, mapping, batches = build(lock["responses"], args.index_pin, lock["criteria"])
    require(lock["mapping"] == mapping, "changed_mapping")
    grades, inputs = {}, {}
    for name, batch in batches.items():
        require(pin(batch) == lock["keys"][name]["packet"], "changed_packet")
        path = getattr(args, name)
        recipe = recipes["audit" if name == "audit" else "judge"]
        grades[name], inputs[name] = ingest(path, batch, recipe)
    result = score(answers["tasks"], truth["tasks"], mapping, grades)
    require(result["primary"]["tasks"] == 117
            and result["history_sensitivity"]["complete"]["primary"]["tasks"] == 116, "task_denominators")
    receipt = {"manifest": args.manifest, "reviewers": identity, "reviewer_pin": args.reviewer_pin,
               "verdicts": inputs, "aggregate": result}
    show({"result": result, "pin": seal(WORK / "result.json", "score", receipt)})


if __name__ == "__main__":
    main()
