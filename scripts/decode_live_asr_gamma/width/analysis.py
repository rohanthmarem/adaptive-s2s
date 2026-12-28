from __future__ import annotations

from ..cadence import analysis as metrics
from ..cadence_paired.report import accounting
from ..prefix import analysis as control
from . import timing
from .plan import MODES, OUT, ROOT, SPEC, ordered, schedule, source

DESIGN = SPEC["design"]
RULE = SPEC["decision"]


def gates(old, new, before, after):
    baseline, candidate = old["ms"]["endpoint"], new["ms"]["endpoint"]
    return {
        "p95": bool(baseline and candidate and candidate["p95"] <= baseline["p95"] * RULE["p95_max_ratio"]),
        "p50": bool(baseline and candidate and candidate["p50"] <= baseline["p50"] * RULE["p50_max_ratio"]),
        "work_cpu": new["ms"]["cpu"]["total"] <= old["ms"]["cpu"]["total"] * RULE["work_cpu_max_ratio"],
        "worker_cpu": after <= before * RULE["worker_cpu_max_ratio"],
        "pending": new["peak_pending_samples"]["max"] <= old["peak_pending_samples"]["max"],
        **{key: new["overruns"][key] <= old["overruns"][key] for key in ("arrival", "blocking", "callback")},
    }


def clean(rows, summary, timeline):
    return (
        control.quality(summary) and summary["endpoints"] == DESIGN["expected_endpoints"]
        and summary["status"] == {"ok": DESIGN["expected_endpoints"]}
        and summary["abandoned"] == DESIGN["expected_abandoned"]
        and timeline["updates"] == DESIGN["expected_updates"]
        and not summary["calls"] and not summary["fallback_repeats"]
        and all(
            c["trace"]["status"] == "cancelled" and not c["final_updates"] and not c["trace"]["draining"]
            for r in rows for c in r["abandoned"]
        )
    )


def load_order(stage, refs, batches, logs):
    expected = schedule(stage)
    if any([(x["block"], x["arm"]) for x in source_rows] != expected for source_rows in (batches, logs)):
        raise ValueError("Changed native order")
    rows = control.groups(ordered(refs, expected[0][0]), batches)
    canonical = []
    for arm, values in rows.items():
        by_id = {r["id"]: r for r in values}
        rows[arm] = [by_id[r["id"]] for r in refs]
        canonical.append([v["id"] for v in rows[arm]])
    if len(set(canonical[0])) != len(refs) or len(refs) != DESIGN["windows"]:
        raise ValueError("Repeated development window")
    return rows


def describe(refs, rows, batches, logs):
    summaries = {arm: metrics.summary(values) for arm, values in rows.items()}
    timelines = {arm: timing.timeline(values, arm in MODES) for arm, values in rows.items()}
    cpu = {log["arm"]: log["cpu_s"] for log in logs}
    checks = {arm + "_clean": clean(values, summaries[arm], timelines[arm]) for arm, values in rows.items()}
    changes = {"wheel_to_zero": control.changes(rows["wheel"], rows["zero"])}
    checks["rebuild_identity"] = changes["wheel_to_zero"]["identical"]
    checks["same_calls"] = timing.signature(rows["zero"]) == timing.signature(rows["eight"])
    for arm in MODES:
        checks[arm + "_graph_coverage"] = all(
            totals["calls"] > 0 for totals in timelines[arm]["stop"]["graph_ms_per_update"].values()
        )
    for arm in RULE["controls_each_pass"]:
        match = control.changes(rows[arm], rows["eight"])
        changes[arm + "_to_eight"] = match
        checks[arm + "_exact"] = match["identical"]
        for key, value in gates(summaries[arm], summaries["eight"], cpu[arm], cpu["eight"]).items():
            checks[arm + "_" + key] = value
    return {
        "checks": checks, "paired": changes, "summaries": summaries, "timelines": timelines,
        "accounting": {arm: accounting(values) for arm, values in rows.items()},
        "workers": [{k: v for k, v in batch.items() if k != "primary"} for batch in batches],
        "worker_cpu_s": cpu, "worker_wall_s": {log["arm"]: log["wall_s"] for log in logs},
        "blocks": {
            label: {
                arm: metrics.summary([r for ref, r in zip(refs, values, strict=True) if ref["block"] == index])
                for arm, values in rows.items()
            }
            for index, label in enumerate(("A", "B"))
        },
    }


def both(refs, first, second):
    a, b = first, second
    previous = load_order("first", refs, *a)
    current = load_order("second", refs, *b)
    reports = {"first": describe(refs, previous, *a), "second": describe(refs, current, *b)}
    repeated = {arm: control.changes(previous[arm], current[arm]) for arm in previous}
    same = all(c["identical"] for c in repeated.values())
    calls = all(timing.signature(previous[arm]) == timing.signature(current[arm]) for arm in MODES)
    return {
        "passes": reports, "same_input_repeats": repeated, "repeat_parity": same, "same_native_calls": calls,
        "unique_windows": len(refs), "unique_meetings": len({r["meeting"] for r in refs}),
        "criteria_met": same and calls and all(all(r["checks"].values()) for r in reports.values()),
        "promotion": False,
    }


def comparison(stage, refs, batches, logs, noise=None):
    from .pilot import validate

    if noise is not None or stage not in ("first", "second"):
        raise ValueError("Unexpected analysis stage")
    if stage == "first":
        load_order("first", refs, batches, logs)
        return {"retained_windows": [len(b["primary"]) for b in batches], "decision": None}
    first_record = source.read(ROOT / "first.json")
    prior = []
    for (block, arm), log in zip(schedule("first"), first_record["logs"], strict=True):
        path = OUT / "work" / "first" / f"{block}_{arm}.json"
        if source.digest(path) != log["worker_sha256"]:
            raise ValueError("Changed first pass receipt")
        raw = source.read(path)
        validate(raw, path, block, arm)
        prior.append(raw)
    return both(refs, (prior, first_record["logs"]), (batches, logs))
