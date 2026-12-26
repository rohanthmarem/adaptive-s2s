from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from itertools import groupby
from statistics import fmean

from scripts.maptask_download import WORK, read_checked

TASKS = ("target", "next_reply")
PRIMARY = ("text", "speaker", "role")


def load_records(split, *, labels=None):
    if split not in {"pilot", "train", "dev", "test"}:
        raise ValueError("Unrecognized split")
    if labels is None:
        labels = split != "test"
    if split == "test" and labels:
        raise ValueError("Test answers require a separate frozen prediction join")
    folder = WORK / split
    integrity = json.loads((folder / "integrity.json").read_bytes())
    if integrity["part"] != split:
        raise ValueError("Mismatched corpus partition")
    tables = ["manifest", "neutral", "metadata"]
    if labels:
        tables.append("labels")
    records = [{} for _ in range(integrity["counts"]["moves"])]
    for name in tables:
        raw = read_checked(folder / (name + ".jsonl"), integrity["sha256"][name])
        for row, line in zip(records, raw.splitlines(), strict=True):
            data = json.loads(line)
            if row and row["id"] != data["id"]:
                raise ValueError("Manifest order changed")
            if name != "labels" and any(
                x in data for x in ("act", "target", "next_act", "next_reply", "next_status")
            ):
                raise ValueError("Unexpected outcome in blinded data")
            row.update(data)
    if [x["id"] for x in records] != sorted({x["id"] for x in records}):
        raise ValueError("Expected distinct sorted clip IDs")
    return records


def optimal_pairs(positive, negative, ratio=None):
    def ordered(rows):
        return sorted((r["frames"], r["id"]) for r in rows)

    left, right = ordered(positive), ordered(negative)
    if not left or not right:
        return []
    previous = [(0, 0.0)] * (len(right) + 1)
    trace = []
    for a, _ in left:
        row = [(0, 0.0)]
        steps = bytearray(len(right) + 1)
        for j, (b, _) in enumerate(right, 1):
            best = previous[j]
            if row[-1] > best:
                best = row[-1]
                steps[j] = 1
            if ratio is None or max(a, b) <= ratio * min(a, b):
                n, cost = previous[j - 1]
                match = n + 1, cost - abs(math.log(a / b))
                if match > best:
                    best = match
                    steps[j] = 2
            row.append(best)
        previous = row
        trace.append(steps)
    result = []
    i, j = len(left), len(right)
    while i and j:
        direction = trace[i - 1][j]
        if direction == 2:
            result.append((left[i - 1][1], right[j - 1][1]))
        i -= direction != 1
        j -= direction != 0
    return result[::-1]


def match(records, *, task="target", fields=PRIMARY, ratio=None):
    if task not in TASKS or ratio is not None and ratio < 1:
        raise ValueError("Invalid matching configuration")
    buckets = defaultdict(lambda: ([], []))
    for r in records:
        if r[task] is not None:
            buckets[tuple(r[f] for f in fields)][r[task]].append(r)
    return [pair for no, yes in buckets.values() for pair in optimal_pairs(yes, no, ratio)]


def rank(left, right):
    return 1.0 if left > right else 0.5 if left == right else 0.0


def auc(rows, scores, task):
    ordered = sorted((scores[r["id"]], r[task]) for r in rows)
    count = below = wins = 0
    for _, group in groupby(ordered, key=lambda x: x[0]):
        labels = Counter(y for _, y in group)
        wins += labels[1] * (below + 0.5 * labels[0])
        count += labels[1]
        below += labels[0]
    return wins / (count * below) if count and below else None


def sign_probability(sums):
    values = [round(x * 2) for x in sums]
    distribution = Counter({0: 1})
    for x in values:
        new = Counter()
        for total, n in distribution.items():
            new[total - x] += n
            new[total + x] += n
        distribution = new
    observed = abs(sum(values))
    return sum(n for v, n in distribution.items() if abs(v) >= observed) / distribution.total()


def clustered(values, keys):
    groups = defaultdict(list)
    for v, k in zip(values, keys, strict=True):
        groups[k].append(v)
    n = len(values)
    g = len(groups)
    result = {"clusters": g, "delta": fmean(values) if n else None, "ci95": None}
    if g < 2:
        return result
    mean = result["delta"]
    sums = [sum(v) for v in groups.values()]
    var = sum((sum(group) - len(group) * mean) ** 2 for group in groups.values()) * g / (g - 1) / (n * n)
    radius = 1.96 * math.sqrt(var)
    deleted = [(sum(sums) - sum(group)) / (n - len(group)) for group in groups.values()]
    result.update(
        ci95=[mean - radius, mean + radius],
        delete_one_range=[min(deleted), max(deleted)],
        equal_weight=fmean(fmean(x) for x in groups.values()),
        two_sided_sign_p=sign_probability(sums),
    )
    return result


def pair_summary(rows, pairs, scores, baseline, threshold):
    def grades(values):
        return [rank(values[a], values[b]) for a, b in pairs]

    credit = grades(scores)
    solved = sum(scores[a] > threshold and scores[b] <= threshold for a, b in pairs)
    result = {
        "pairs": len(pairs),
        "both_right": solved,
        "ties": credit.count(0.5),
        "both_wrong": sum(scores[b] > threshold and scores[a] <= threshold for a, b in pairs),
        "rank_accuracy": fmean(credit) if pairs else None,
        "same_dialogue": sum(rows[a]["dialogue"] == rows[b]["dialogue"] for a, b in pairs),
        "lexical_types": len({rows[a]["text"] for a, _ in pairs}),
    }
    if not pairs:
        return result
    ratios = [
        max(rows[a]["frames"], rows[b]["frames"]) / min(rows[a]["frames"], rows[b]["frames"])
        for a, b in pairs
    ]
    result["mean_duration_ratio"] = fmean(ratios)
    if baseline is not None:
        base = grades(baseline)
        result["baseline_rank"] = fmean(base)
        result["baseline_both_right"] = sum(
            baseline[a] > threshold and baseline[b] <= threshold for a, b in pairs
        )
    if not all(rows[a]["speaker"] == rows[b]["speaker"] for a, b in pairs):
        return result
    for field in ("speaker", "group"):
        keys = [rows[a][field] for a, _ in pairs]
        result[field + "_vs_chance"] = clustered([v - 0.5 for v in credit], keys)
        if baseline is not None:
            result[field + "_vs_baseline"] = clustered(
                [x - y for x, y in zip(credit, base, strict=True)], keys
            )
    return result


def binary_summary(records, scores, task, threshold):
    counts = Counter((r[task], int(scores[r["id"]] > threshold)) for r in records)
    recalls = []
    for label in (0, 1):
        n = counts[label, 0] + counts[label, 1]
        if n:
            recalls.append(counts[label, label] / n)
    return {
        "n": len(records),
        "positive": counts[1, 1] + counts[1, 0],
        "tp": counts[1, 1],
        "fp": counts[0, 1],
        "tn": counts[0, 0],
        "fn": counts[1, 0],
        "auc": auc(records, scores, task),
        "balanced_accuracy": fmean(recalls) if len(recalls) == 2 else None,
    }


def evaluate(records, scores, *, task="target", baseline=None, threshold=0.0):
    if task not in TASKS or not math.isfinite(threshold):
        raise ValueError("Invalid target or threshold")
    rows = {r["id"]: r for r in records}
    if len(rows) != len(records):
        raise ValueError("Duplicate records")
    scores = {k: float(v) for k, v in scores.items()}
    if baseline is not None:
        baseline = {k: float(v) for k, v in baseline.items()}
    eligible = [r for r in records if r[task] is not None]
    for r in eligible:
        if r[task] not in (0, 1) or r["frames"] <= 0:
            raise ValueError("Unknown label or invalid duration")
    for values in (scores, baseline):
        if values is not None and any(
            r["id"] not in values or not math.isfinite(values[r["id"]]) for r in eligible
        ):
            raise ValueError("Incomplete or non-finite scores")
    result = binary_summary(eligible, scores, task, threshold)
    if baseline is not None:
        result["baseline"] = binary_summary(eligible, baseline, task, threshold)
    samples = {
        "primary": match(eligible, task=task),
        "duration": match(eligible, task=task, ratio=1.25),
        "dialogue": match(eligible, task=task, fields=(*PRIMARY, "dialogue")),
        "no_overlap": match([r for r in eligible if not r["overlap_frames"]], task=task),
        "speaker": match(eligible, task=task, fields=("text", "speaker")),
    }
    result["matched"] = {
        name: pair_summary(rows, pairs, scores, baseline, threshold) for name, pairs in samples.items()
    }
    if task == "target" and all(r["id"] in scores and math.isfinite(scores[r["id"]]) for r in records):
        by_act = defaultdict(list)
        for r in records:
            by_act[r["act"]].append(scores[r["id"]] > threshold)
        result["predicted_request"] = {k: {"n": len(v), "rate": fmean(v)} for k, v in sorted(by_act.items())}
    return result
