import json
import math
import statistics
from collections import defaultdict

from scripts.stress_understanding_eval import rounded
from scripts.stress_understanding_gpu import PAYLOAD, load_requests, parse_log
from scripts.stress_understanding_lm import LOCAL, PLAN_SHA, PUBLIC
from scripts.stress_understanding_source import atomic, checked, sha

MAP_SHA = "95b9002308495df4980f6cf0c05d90c22acd4a5144ac2a2fb13da090189cb2b1"
CASES = ("no_cue", "cue", "shift", "shuffle", "swap")


def payoff(margin):
    return 0.5 if margin == 0 else float(margin > 0)


def measure(order_keys, label, scores, neutral=None):
    a, b, _ = scores[order_keys[0]]
    c, d, _ = scores[order_keys[1]]
    sign = 1 - 2 * label
    f, r = sign * (a - b), sign * (d - c)
    forward, reverse = payoff(f), payoff(r)
    margin = (f + r) * 0.5
    values = {
        "accuracy": (forward + reverse) * 0.5,
        "original": forward,
        "reversed": reverse,
        "both_orders": float(min(f, r) > 0),
        "disagreement": float(forward != reverse),
        "symmetrized": payoff(margin),
        "log_odds": margin,
    }
    if neutral is not None:
        values["cue_only"] = payoff(margin - neutral)
    return values


def by_item(row, scores):
    no_cue = measure(row["no_cue"], row["label"], scores)
    result = {"no_cue": no_cue}
    for condition in ("cue", "shift", "swap"):
        if condition in row:
            result[condition] = measure(row[condition], row["label"], scores, no_cue["log_odds"])
    null = [measure(order, row["label"], scores, no_cue["log_odds"]) for order in row["shuffle"]]
    result["shuffle"] = {k: statistics.fmean(m[k] for m in null) for k in null[0]}
    return result


def estimate(rows, values):
    if not values:
        return None
    groups = defaultdict(list)
    for k, v in values.items():
        groups[rows[k]["cluster"]].append(v)
    n = len(values)
    g = len(groups)
    point = statistics.fmean(values.values())
    ci = None
    if g > 1:
        var = g / (g - 1) * math.fsum((math.fsum(x) - len(x) * point) ** 2 for x in groups.values()) / n**2
        ci = [point - 1.96 * math.sqrt(var), point + 1.96 * math.sqrt(var)]
    return {"mean": point, "ci95": ci, "clusters": g}


def summary(rows, results):
    keys = list(rows)
    paired = [k for k in keys if rows[k]["other"] in rows]
    strict_keys = [k for k in paired if k < rows[k]["other"]]
    aggregates = {}
    by_case = {}
    for name in CASES:
        subset = [k for k in keys if name in results[k]]
        if not subset:
            continue
        values = {k: results[k][name] for k in subset}
        joint = {k: values[k]["both_orders"] * values[rows[k]["other"]]["both_orders"] for k in strict_keys}
        metrics = {col: statistics.fmean(v[col] for v in values.values()) for col in values[subset[0]]}
        metrics.update(
            clips=len(subset),
            paired_accuracy=statistics.fmean(values[k]["accuracy"] for k in paired) if paired else None,
            correct_orders=math.fsum(2 * v["accuracy"] for v in values.values()),
            correct_both_orders=math.fsum(v["both_orders"] for v in values.values()),
            solved_pairs=math.fsum(joint.values()),
        )
        aggregates[name] = metrics
        by_case[name] = values, joint
    deltas = {}
    for name, (values, joint) in by_case.items():
        if name == "cue":
            continue
        cue, success = by_case["cue"]
        deltas[name] = {
            "overall": estimate(rows, {k: cue[k]["accuracy"] - v["accuracy"] for k, v in values.items()}),
            "paired": estimate(rows, {k: cue[k]["accuracy"] - values[k]["accuracy"] for k in paired}),
            "paired_both_orders": estimate(
                rows, {k: cue[k]["both_orders"] - values[k]["both_orders"] for k in paired}
            ),
            **{
                "paired_" + metric: estimate(rows, {k: cue[k][metric] - values[k][metric] for k in paired})
                for metric in ("original", "reversed", "symmetrized")
            },
            "solved_pairs": estimate(rows, {k: success[k] - joint[k] for k in strict_keys}),
        }
    return {"clips": len(keys), "pairs": len(strict_keys), "conditions": aggregates, "cue_minus": deltas}


def speech(rows, scores):
    items = {row["id"]: row for row in rows}
    data = {k: by_item(row, scores) for k, row in items.items()}
    result = summary(items, data)
    same = {k: r for k, r in items.items() if r["same_input"]}
    identical = {
        k: r
        for k, r in items.items()
        if r["other"] in items and set(r["no_cue"]) == set(items[r["other"]]["no_cue"])
    }
    if len(identical) != result["pairs"] * 2:
        result["identical_input"] = summary(identical, data)
        result["lexically_matched"] = summary(same, data)
    admitted = {k: r for k, r in items.items() if r["admitted"]}
    if admitted:
        result["above_gate"] = summary(admitted, data)
    return result


def invariance(rows, scores):
    by_pair = defaultdict(list)
    baseline, marked = [], []
    spoiled = 0
    for row in rows:
        initial = measure(row["no_cue"], row["label"], scores)
        variants = [measure(order, row["label"], scores) for order in row["positions"]]
        passed = all(v["both_orders"] for v in variants)
        by_pair[row["pair"]].append((initial["both_orders"], passed))
        spoiled += int(initial["both_orders"] and not passed)
        baseline.append(initial)
        marked.extend(variants)
    if not all(len(x) == 2 for x in by_pair.values()):
        raise ValueError("Incomplete factual contrast")
    return {
        "pairs": len(by_pair),
        "utterances": len(rows),
        "marked_positions": len(marked),
        "no_cue_accuracy": statistics.fmean(x["accuracy"] for x in baseline),
        "marked_accuracy": statistics.fmean(x["accuracy"] for x in marked),
        "baseline_both_orders": sum(x["both_orders"] for x in baseline),
        "spoiled_at_any_position": spoiled,
        "both_polarities_without_cues": sum(all(a for a, _ in pair) for pair in by_pair.values()),
        "both_polarities_all_positions_and_orders": sum(
            all(a and b for a, b in pair) for pair in by_pair.values()
        ),
    }


def required(row):
    keys = set()
    for condition in ("no_cue", "cue", "shift", "swap"):
        keys.update(row.get(condition, []))
    for group in row.get("positions", row.get("shuffle", [])):
        keys.update(group)
    return keys


def assess(rows, scores):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    result = {}
    for name, group in groups.items():
        keys = set().union(*(required(r) for r in group))
        missing = len(keys - scores.keys())
        if missing:
            result[name] = {"missing_prompts": missing, "complete": False}
        else:
            compute = invariance if name == "invariance" else speech
            result[name] = {"complete": True, **compute(group, scores)}
    return result


def timing(batches, scores):
    ms = sum(row["ms"] for row in batches)
    tokens = sum(row["tokens"] for row in batches)
    single = [row["ms"] for row in batches[1:25] if len(row["scores"]) == 1]
    if not scores:
        return {"scored": 0}
    return {
        "scored": len(scores),
        "input_tokens": tokens,
        "padded_tokens": sum(row["padded_tokens"] for row in batches),
        "forward_ms": ms,
        "mean_ms_per_prompt": ms / len(scores),
        "prefill_tokens_per_second": 1000 * tokens / ms,
        "single_n": len(single),
        "single_median_ms": statistics.median(single) if single else None,
        "single_p95_ms": sorted(single)[math.ceil(0.95 * len(single)) - 1] if single else None,
        "mean_constrained_probability_mass": statistics.fmean(
            math.exp(a) + math.exp(b) for a, b, _ in scores.values()
        ),
        "first_token_unconstrained_in_AB": statistics.fmean(allowed for _, _, allowed in scores.values()),
    }


def main():
    requests = load_requests((PUBLIC / "requests.jsonl").read_bytes())
    rows = [json.loads(line) for line in checked(LOCAL / "map.jsonl", MAP_SHA).splitlines()]
    raw = (PUBLIC / "scores.jsonl").read_bytes()
    header, batches, scores, done = parse_log(raw, requests)
    data = {
        "plan": PLAN_SHA,
        "payload": PAYLOAD,
        "local_map": MAP_SHA,
        "scores_sha256": sha(raw),
        "header": header,
        "completion": done,
        "health": timing(batches, scores),
        "results": assess(rows, scores),
    }
    name = "summary.json" if done else "incomplete.json"
    atomic(
        LOCAL / name, (json.dumps(rounded(data), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    )
    print(name, len(scores), len(requests), [k for k, v in data["results"].items() if v["complete"]])


if __name__ == "__main__":
    main()
