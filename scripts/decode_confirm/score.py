from __future__ import annotations

import statistics

from decode_confirm.design import ARMS, COLD, IDS, ordering
from decode_kernels.analysis import valid


def clock(value):
    valid(len(value) == 3 and all(type(n) is int and n >= 0 for n in value), "invalid_clock")
    return value


def add(*values):
    return [sum(parts) for parts in zip(*(clock(v) for v in values), strict=True)]


def row_evidence(row, reference):
    steps = reference["steps"]
    valid(row["index"] == reference["index"] and row["arm"] in ARMS
          and row["ids_sha256"] == reference["ids_sha256"] and row["stop"] == reference["stop"]
          and len(row["later"]) + 1 == row["steps"] == steps and row["limited"] == reference["limited"],
          "changed_reply")
    valid(row["updates"] == (steps - 1) * 18
          and row["projections"] == (150 if row["arm"] == "sme" else 0)
          and row["misses"] == 0, "projection_fallback")
    valid(add(row["trim"], row["hook"], row["generation_first"]) == clock(row["first"])
          and add(row["generation_first"], *row["later"]) == clock(row["generation_full"])
          and add(row["trim"], row["hook"], row["generation_full"], row["materialize"]) == clock(row["full"])
          and min(row["first"]) > 0 and row["native_threads"] >= 1, "clock_accounting")


def distribution(xs):
    values = sorted(xs)
    size = len(values)
    return dict(n=size, total=sum(values), p50=statistics.median(values) if size else None,
                p95=values[(95 * size - 1) // 100] if size else None, maximum=values[-1] if size else None)


def stats(samples):
    return {name: distribution(row[i] for row in samples) for i, name in enumerate(("wall", "cpu", "thread"))}


def summarize(rows):
    report = {key: stats([r[key] for r in rows]) for key in
              ("first", "full", "trim", "hook", "generation_first", "generation_full", "materialize")}
    report["later"] = stats([step for row in rows for step in row["later"]])
    report["after_first"] = stats([add([0, 0, 0], *row["later"]) for row in rows])
    later_count = sum(len(r["later"]) for r in rows)
    report["tokens"] = len(rows) + later_count
    report["limited"] = sum(r["limited"] for r in rows)
    report["output_tokens_per_second"] = report["tokens"] * 1e9 / report["full"]["wall"]["total"]
    report["later_tokens_per_second"] = (
        later_count * 1e9 / report["later"]["wall"]["total"] if later_count else None
    )
    report["projections"] = sum(r["projections"] for r in rows)
    report["updates"] = sum(r["updates"] for r in rows)
    report["misses"] = sum(r["misses"] for r in rows)
    report["native_threads"] = sorted({r["native_threads"] for r in rows})
    return report


def gates(report):
    baseline, candidate = (report[name] for name in ARMS)

    def le(group, stat, a, b, metric="wall"):
        return b * candidate[group][metric][stat] <= a * baseline[group][metric][stat]

    tests = {f"{key}_{stat}": le(key, stat, 4, 5)
             for key in ("first", "full") for stat in ("p50", "p95")}
    tests.update(full_wall_total=le("full", "total", 4, 5), full_cpu_total=le("full", "total", 4, 5, "cpu"),
                 later_p50=le("later", "p50", 21, 20), later_p95=le("later", "p95", 11, 10))
    return tests


def deltas(pairs, key):
    diffs = {index: pair["sme"][key][0] - pair["d15"][key][0] for index, pair in pairs.items()}
    return dict(faster=sum(v < 0 for v in diffs.values()), equal=sum(v == 0 for v in diffs.values()),
                slower=sum(v > 0 for v in diffs.values()), worst_ns=max(diffs.values()),
                worst_id=max(diffs, key=diffs.get))


def summary(rows):
    pairs = {}
    for row in rows:
        pairs.setdefault(row["index"], {})[row["arm"]] = row
    result = {arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ARMS}
    result["paired"] = {key: deltas(pairs, key) for key in ("first", "full")}
    changes = {}
    for group in ("first", "full", "later", "after_first"):
        for metric in ("wall", "cpu"):
            baseline, candidate = (result[arm][group][metric] for arm in ARMS)
            for stat in ("p50", "p95", "maximum", "total"):
                left, right = baseline[stat], candidate[stat]
                if left is not None and right is not None:
                    changes[f"{group}_{metric}_{stat}"] = dict(delta_ns=right - left,
                                                               ratio=right / left if left else None)
    result["sme_vs_d15"] = changes
    tails = [(index, i, b[0] - a[0]) for index, pair in pairs.items()
             for i, (a, b) in enumerate(zip(pair["d15"]["later"], pair["sme"]["later"], strict=True), 1)]
    result["later_slower"] = sum(diff > 0 for _, _, diff in tails)
    result["worst_later"] = list(max(tails, key=lambda item: item[2])) if tails else None
    return result


def analyze(rows, audits, unique):
    expected = [item for mirror in (0, 1) for item in ordering(mirror)]
    valid([(r["mirror"], r["index"], r["arm"]) for r in rows] == expected, "warm_order")
    valid([r["index"] for r in audits] == list(IDS), "audit_order")
    reference = {r["index"]: r for r in audits}
    for row in rows:
        row_evidence(row, reference[row["index"]])
    reports = []
    for mirror in (0, 1):
        sweep = [r for r in rows if r["mirror"] == mirror]
        report = summary(sweep)
        for arm in ARMS:
            full = report[arm]["full"]
            valid(100 * full["cpu"]["total"] <= 102 * full["thread"]["total"] + 100_000_000,
                  "parallel_cpu")
            valid(report[arm]["later"]["wall"]["n"] > 0, "no_later")
        report["mandatory"] = gates(report)
        report["passed"] = all(report["mandatory"].values())
        if not unique["all_distinct"]:
            subset = [r for r in sweep if r["index"] in unique["first_new_ids"]]
            report["first_new_only"] = summary(subset) if subset else None
        report["per_shape"] = by_shape(sweep, reference)
        reports.append(report)
    return dict(sweeps=reports, warm_passed=all(r["passed"] for r in reports))


def by_shape(sweep, reference):
    shapes = {i: tuple(item["shape"]) for i, item in reference.items()}
    result = []
    for shape in sorted(set(shapes.values())):
        subset = [r for r in sweep if shapes[r["index"]] == shape]
        parts = {"shape": list(shape), "pairs": len(subset) // 2}
        for arm in ARMS:
            rows = [r for r in subset if r["arm"] == arm]
            parts[arm] = {key: distribution(row[key][0] for row in rows) for key in ("first", "full")}
            parts[arm]["later"] = distribution(step[0] for row in rows for step in row["later"])
        result.append(parts)
    return result


def cold_summary(rows, audits):
    valid([(r["index"], r["arm"]) for r in rows] == list(COLD.values()), "cold_order")
    reference = {r["index"]: r for r in audits}
    for row in rows:
        row_evidence(row, reference[row["index"]])
        valid(row["launch_first_ns"] == row["startup_ns"] + row["first"][0]
              and row["launch_full_ns"] == row["startup_ns"] + row["full"][0]
              and row["startup_ns"] > 0, "cold_clock")
    return [{key: row[key] for key in ("index", "arm", "launch_first_ns", "launch_full_ns", "startup_ns",
                                       "first", "full", "ids_sha256", "stop", "limited", "native_threads")}
            for row in rows]
