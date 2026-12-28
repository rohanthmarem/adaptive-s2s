from __future__ import annotations

from collections import Counter

from ..cadence import analysis as metrics
from ..cadence_paired.report import accounting
from ..empty.analysis import distribution
from ..prefix import analysis as control
from .plan import SPEC
from .telemetry import GRAPHS, MODES, verify_start

DESIGN = SPEC["design"]
RULE = SPEC["decision"]


def signature(update):
    return (
        update["stopping"],
        [[(name, stage["calls"]) for name, stage in sorted(event.items())] for event in update["events"]],
    )


def updates(rows):
    return [
        update for row in rows for kind in ("endpoints", "abandoned")
        for capture in row[kind] for update in capture["updates"]
    ]


def gates(left, right, worker_left, worker_right):
    old = left["ms"]["endpoint"]
    new = right["ms"]["endpoint"]
    return {
        "p95": bool(old and new and new["p95"] <= old["p95"] * RULE["p95_ratio_at_most"]),
        "p50": bool(old and new and new["p50"] <= old["p50"] * RULE["p50_ratio_at_most"]),
        "work_cpu": right["ms"]["cpu"]["total"] <= left["ms"]["cpu"]["total"] * RULE["work_cpu_ratio_at_most"],
        "worker_cpu": worker_right <= worker_left * RULE["worker_cpu_ratio_at_most"],
        "pending": right["peak_pending_samples"]["max"] <= left["peak_pending_samples"]["max"],
        **{key: right["overruns"][key] <= left["overruns"][key] for key in RULE["no_more_overruns"]},
    }


def stage_stats(events, stage):
    rows = [event[stage] if event else {} for event in events]
    return {
        "calls": sum(r.get("calls", 0) for r in rows),
        "errors": sum(r.get("failures", 0) for r in rows),
        "updates_with_work": sum(bool(r.get("calls")) for r in rows),
        "slowest_call_ms": max((r.get("peak_wall", 0) for r in rows), default=0) / 1e6,
        **{key + "_ms": distribution(r.get(key, 0) / 1e6 for r in rows) for key in ("wall", "cpu")},
    }


def summarize_phase(items):
    events = [u["events"][0] if u["events"] else {} for u in items]
    if any(len(u["events"]) > 1 for u in items) or any(e and set(e) != set(GRAPHS) for e in events):
        raise ValueError("Unexpected stage telemetry layout")
    return {
        "updates": len(events), "no_graph_work": sum(not e for e in events),
        "stages": {name: stage_stats(events, name) for name in GRAPHS},
        **{key + "_ms": distribution(sum(v[key] for v in e.values()) / 1e6 for e in events) for key in ("wall", "cpu")},
    }


def trace(rows):
    items = updates(rows)
    finals = [u for u in items if u["stopping"]]
    return {
        "stop": summarize_phase(finals),
        "partial": summarize_phase([u for u in items if not u["stopping"]]),
    }


def by_block(refs, rows):
    result = {}
    for index, label in enumerate(("A", "B")):
        result[label] = {}
        for arm, data in rows.items():
            selected = [row for ref, row in zip(refs, data, strict=True) if ref["block"] == index]
            summary = metrics.summary(selected)
            result[label][arm] = {
                "windows": len(selected), "endpoints": summary["endpoints"],
                "endpoint_ms": summary["ms"]["endpoint"], "work_cpu_ms": summary["ms"]["cpu"]["total"],
                "overruns": summary["overruns"], "max_pending": summary["peak_pending_samples"]["max"],
            }
    return result


def clean(rows, summary):
    expected = DESIGN["expected_endpoints"]
    return (
        control.quality(summary)
        and summary["endpoints"] == expected and summary["status"] == {"ok": expected}
        and summary["abandoned"] == DESIGN["expected_abandoned"]
        and not summary["calls"] and not summary["fallback_repeats"]
        and len(updates(rows)) == DESIGN["expected_updates"]
        and all(
            c["trace"]["status"] == "cancelled" and not c["final_updates"] and not c["trace"]["draining"]
            for row in rows for c in row["abandoned"]
        )
    )


def comparison(stage, refs, batches, logs, noise=None):
    from ..prefix.run import schedule

    expected = schedule(stage)
    if (
        stage != "pilot" or noise is not None
        or [(b["block"], b["arm"]) for b in batches] != expected
        or [(log["block"], log["arm"]) for log in logs] != expected
    ):
        raise ValueError("Changed worker order")
    rows = control.groups(refs, batches)
    summaries = {arm: metrics.summary(data) for arm, data in rows.items()}
    stages = {arm: trace(rows[arm]) for arm in MODES}
    cpu, wall = Counter(), Counter()
    for batch, log in zip(batches, logs, strict=True):
        arm = batch["arm"]
        verify_start(arm, batch["startup"]["threads"])
        cpu[arm] += log["cpu_s"]
        wall[arm] += log["wall_s"]
    equal_work = (
        [signature(u) for u in updates(rows["native"])] == [signature(u) for u in updates(rows["shared"])]
        and all(
            sum(report[phase]["stages"][name]["calls"] for phase in ("stop", "partial")) > 0
            for report in stages.values() for name in GRAPHS
        )
    )
    checks = {arm + "_clean": clean(data, summaries[arm]) for arm, data in rows.items()}
    checks["stage_counts"] = equal_work
    pairs = {"wheel_vs_native": control.changes(rows["wheel"], rows["native"])}
    checks["matched_rebuild"] = pairs["wheel_vs_native"]["identical"]
    for arm in RULE["compare_each"]:
        match = control.changes(rows[arm], rows["shared"])
        pairs[arm + "_vs_shared"] = match
        checks[arm + "_exact"] = match["identical"]
        rules = gates(summaries[arm], summaries["shared"], cpu[arm], cpu["shared"])
        checks.update({arm + "_" + key: passed for key, passed in rules.items()})
    return {
        "checks": checks, "criteria_met": all(checks.values()), "paired": pairs,
        "summaries": summaries, "stage_by_update": stages,
        "accounting": {arm: accounting(data) for arm, data in rows.items()},
        "workers": [{k: v for k, v in b.items() if k != "primary"} for b in batches],
        "worker_cpu_s": dict(cpu), "worker_wall_s": dict(wall),
        "by_block": by_block(refs, rows),
        "by_length": {
            kind: {arm: metrics.summary([r for r in data if r["kind"] == kind]) for arm, data in rows.items()}
            for kind in sorted({r["kind"] for r in refs})
        },
    }
