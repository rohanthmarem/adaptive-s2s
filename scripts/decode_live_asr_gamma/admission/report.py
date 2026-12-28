from __future__ import annotations

from .audit import GRAPHS, gates, project, summarize


def verify_counts(scope, summary, timeline, refs):
    counts = summary["counts"]
    observed = {
        "windows": summary["windows"],
        "meetings": len({r["meeting"] for r in refs}),
        "speakers": len({r["speaker"] for r in refs}),
        "words": counts["ref"],
        "callbacks": summary["frames"],
        "rate": 16000,
        "endpoints": summary["endpoints"],
        "windows_with_endpoint": summary["endpoint_windows"],
        "abandoned": summary["abandoned"],
        "partials": timeline["partial"]["updates"],
        "abandoned_partials": summary["abandoned_partials"],
        "stops": timeline["stop"]["updates"],
        **{name: counts[name] for name in ("substitutions", "deletions", "insertions", "trailing_missing")},
    }
    graphs = {
        stage: [timeline[phase]["graph_ms_per_update"][stage]["calls"] for phase in ("partial", "stop")]
        for stage in scope["graphs"]
    }
    return {
        "previous_denominators_and_edits": observed == scope["expected"],
        "previous_calls": graphs == scope["graphs"],
    }


def report(scope, stage, refs, batches, logs, noise=None):
    from ..cadence import analysis
    from ..cadence_paired.report import accounting
    from ..empty.analysis import distribution
    from ..prefix.analysis import groups
    from ..width import analysis as native, plan, timing

    if (
        stage != "census" or noise is not None or tuple(plan.GRAPHS) != GRAPHS
        or any([(item["block"], item["arm"]) for item in items] != [(-1, "zero")] for items in (batches, logs))
    ):
        raise ValueError("Only the registered native census is allowed")
    refs = plan.ordered(refs, -1)
    rows = groups(refs, batches)["zero"]
    summary = analysis.summary(rows)
    timeline = timing.timeline(rows, True)
    worker_ns = round(logs[0]["cpu_s"] * 1e9)
    turns = [(row["kind"], turn) for row in rows for turn in row["endpoints"]]
    decisions = [project(t, True) for _, t in turns]
    abandoned = [project(t, False) for row in rows for t in row["abandoned"]]
    counts = summarize(decisions)
    aborted = summarize(abandoned)
    checks = verify_counts(scope, summary, timeline, refs) | {
        "native_integrity": native.clean(rows, summary, timeline),
        "stop_frontend_coverage": timeline["stop"]["graph_ms_per_update"]["frontend"]["updates_with_work"] == 42,
        "stop_encoder_coverage": timeline["stop"]["graph_ms_per_update"]["encoder"]["updates_with_work"] == 43,
        "all_updates": counts["partials"] + aborted["partials"] == summary["partials"],
        "unique_windows": len({r["id"] for r in rows}) == len(rows),
        **gates(counts, worker_ns),
    }
    backlog, endpoint = [], []
    for (_, turn), partials in zip(turns, decisions, strict=True):
        clocks = timing.pending(turn)
        removed = clocks["partial_during_recognition_ms"] if any(p.credit_ns for p in partials) else 0
        backlog.append(max(0, clocks["before_flush_ms"] - removed))
        endpoint.append(clocks["endpoint_ms"] - removed)
    raw = batches[0]
    return {
        "checks": checks,
        "feasible_for_separate_trial": all(checks.values()),
        "promotion": False,
        "summary": summary,
        "timeline": timeline,
        "accounting": accounting(rows),
        "natural": counts,
        "abandoned": aborted,
        "by_duration": {
            kind: summarize([g for (k, _), g in zip(turns, decisions, strict=True) if k == kind])
            for kind in sorted({row["kind"] for row in rows})
        },
        "worker_cpu_ns": worker_ns,
        "worker_cpu_share_at_issue": counts["non_frontend_cpu_ns"] / worker_ns,
        "active_paced_cpu_ms": summary["ms"]["cpu"]["total"],
        "worker_wall_s": logs[0]["wall_s"],
        "worker_clock_ms_before_exit": raw["process_cpu_ms"],
        "startup_ms": {k: raw["startup"][k] for k in ("created_ms", "ready_ms", "warmup_ms", "cpu_ms")},
        "worker_threads_at_start_end": [raw["startup"][k] for k in ("threads", "threads_after")],
        "unchanged_service_without_superseded_overlap_ms": {
            "before_flush": distribution(backlog), "endpoint": distribution(endpoint),
        },
    }
