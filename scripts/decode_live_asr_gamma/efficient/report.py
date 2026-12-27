from __future__ import annotations

from collections import Counter
from datetime import datetime

import decode_live_asr_panel as panel
from spoken_reasoning import digest

from ..cpu import report as pilot
from ..receipts import valid_ms
from . import design as d


def check_resource(record, *, preflight=False):
    limit = d.GUARD
    threshold = "launch" if preflight else "running"
    if (
        not valid_ms(record)
        or record["samples"] <= 0
        or record["stable_s"] < limit["stable_s"]
        or record["initial_swapouts"] + limit["new_swapouts"] != record["swapouts"]
        or record["available_gib"] < limit["available_gib"]
        or record["pressure"] != limit["pressure"]
        or record["min_free_mib"] < limit["swap_free_mib"]
        or record["growth_mib"] > limit["preflight_growth_mib" if preflight else "swap_growth_mib"]
        or record["launch_file_backed_gib"] < limit["launch_file_backed_gib"]
        or record["min_file_backed_gib"] < limit[threshold + "_file_backed_gib"]
    ):
        raise ValueError("Unverified resource limits")


def peak_mib(log, worker=0):
    return max(log["sampled_peak_mib"], log["sum_rss_bytes"] / 2**20, worker / 2**20) + (
        log["supervisor_bytes"] / 2**20
    )


def check_run(log):
    check_resource(log["resource"])
    start = datetime.fromisoformat(log["start"])
    end = datetime.fromisoformat(log["deadline"])
    if (
        log["status"] != 0
        or log["stop"] is not None
        or not 0 < log["elapsed_s"] <= (end - start).total_seconds()
        or not log["reaped_cpu_s"] > 0
        or not 0 < log["sum_rss_bytes"] == sum(log["rss_at_peak_bytes"])
        or min(log["sampled_peak_mib"], log["supervisor_bytes"]) <= 0
        or not peak_mib(log) < d.GUARD["max_mib"] - d.GUARD["cutoff_margin_mib"]
    ):
        raise ValueError("Invalid worker run or resource interruption")


def check_batch(batch, seal, block, arm):
    run = batch["guard"]
    check_run(run)
    build = seal["build"]
    mode = d.SPEC["arms"][arm]
    expected = {
        "arm": arm, "marker": mode["marker"], "ort": build["ort"],
        "library": build["stock" if mode["wheel"] else "library"],
    }
    rows = batch["rows"]
    startup = batch["startup"]
    if (
        run["arm"] != arm
        or run["block"] != block
        or run["deadline"] != seal["slot"][1]
        or batch["seal"] != digest(d.SEAL)
        or batch["runtime"] != expected
        or batch["peak"] <= 0
        or peak_mib(run, batch["peak"]) >= d.GUARD["max_mib"]
        or batch["adapter_counts"] != dict(Counter([batch["warmup"], *(r["status"] for r in rows)]))
        or set(startup) != {"load_ms", "ready_ms", "cpu_ms", "threads", "threads_after"}
        or not valid_ms(startup)
        or min(startup.values()) <= 0
        or startup["ready_ms"] <= startup["load_ms"]
        or not startup["cpu_ms"] + sum(r["ms"]["cpu"] for r in rows) <= batch["process_cpu_ms"] + 0.01
        or startup["ready_ms"] + sum(r["ms"]["wall"] for r in rows) > run["elapsed_s"] * 1000
    ):
        raise ValueError("Runtime, startup or batch mismatch")
    for row, target in zip(rows, d.pilot.rows(block), strict=True):
        pilot.check_row(row, target)


def exact(system):
    all_turns = system["all"]
    return (
        all_turns["raw_text_matches"] == all_turns["text_matches"]
        == all_turns["word_clock_matches"] == all_turns["n"] == d.DESIGN["clips"]
        and all_turns["frames"] == d.DESIGN["frames"]
        and all_turns["status"] == {"ok": d.DESIGN["clips"]}
    )


def contrast(base, trial):
    def costs(system):
        main = system["main"]["ms"]
        all_ms = system["all"]["ms"]
        return {
            "all_cpu": all_ms["cpu"]["total"],
            "worker_cpu": system["worker_cpu_s"],
            "main_median_ready": main["ready"]["median"],
            "main_p95_ready": main["ready"]["p95"],
            "all_p95_ready": all_ms["ready"]["p95"],
            "main_p95_backlog": main["backlog"]["p95"],
        }

    reference = costs(base)
    ratios = {k: v / reference[k] if reference[k] > 0 else None for k, v in costs(trial).items()}
    tests = {k: r is not None and r <= d.SCREEN["max_" + k + "_ratio"] for k, r in ratios.items()}
    parity = exact(base) and exact(trial)
    return {"parity": parity, "ratios": ratios, "checks": tests, "pass": parity and all(tests.values())}


def aggregate(batches):
    targets = d.pilot.rows(0) + d.pilot.rows(1)
    systems = {}
    by_arm = {}
    for arm in d.SPEC["arms"]:
        runs = [b for b in batches if b["guard"]["arm"] == arm]
        rows = [r for b in runs for r in b["rows"]]
        by_arm[arm] = rows
        summary = {
            key: pilot.summarize(pilot.subset(rows, key), pilot.subset(targets, key))
            for key in ("all", "main", "brief", "long")
        }
        systems[arm] = summary | {
            "startup": [b["startup"] for b in runs],
            "warmup": [b["warmup"] for b in runs],
            "worker_cpu_s": sum(b["process_cpu_ms"] for b in runs) / 1000,
            "reaped_cpu_s": sum(b["guard"]["reaped_cpu_s"] for b in runs),
            "worker_wall_s": sum(b["guard"]["elapsed_s"] for b in runs),
            "peak_mib": max(peak_mib(b["guard"], b["peak"]) for b in runs),
            "callback_overrun_turns": sum(r["ms"]["callback"] > 32 for r in rows),
            "late_delivery_turns": sum(r["ms"]["delivery_lag"] > 32 for r in rows),
            "worker_overrun_turns": sum(r["stalls"] > 0 for r in rows),
            "timeouts": sum(r["status"] == "timeout" for r in rows),
            "worst_ids": {k: max(rows, key=lambda r: r["ms"][k])["id"] for k in pilot.METRICS},
        }
    comparisons = {}
    for trial in ["native", *d.SCREEN["candidates"]]:
        comparisons[trial] = {}
        for control in d.SCREEN["controls"]:
            if control == trial:
                continue
            comparisons[trial][control] = contrast(systems[control], systems[trial]) | {
                "paired_change_ms": {
                    key: pilot.changes(pilot.subset(by_arm[control], key), pilot.subset(by_arm[trial], key))
                    for key in ("all", "main", "brief", "long")
                }
            }
    passes = {
        arm: all(comparisons[arm][c]["pass"] for c in d.SCREEN["controls"]) for arm in d.SCREEN["candidates"]
    }
    return {"systems": systems, "comparisons": comparisons, "passes": passes}


def collect():
    seal = panel.read(d.SEAL)
    if seal["sources"] != d.sources() or seal["protocol"] != digest(d.ROOT / "protocol.json"):
        raise ValueError("Changed study sources")
    check_run(seal["build_guard"]["guard"])
    if seal["build_guard"]["build"] != seal["build"]:
        raise ValueError("Build changed after compilation")
    prior = seal["preflight"]
    check_resource(prior, preflight=True)
    previous = datetime.fromisoformat(seal["slot"][0]).timestamp()
    batches = []
    files = {}
    for block, arm in d.cases():
        path = d.batch(block, arm)
        batch = panel.read(path)
        check_batch(batch, seal, block, arm)
        run = batch["guard"]
        current = run["resource"]
        start = datetime.fromisoformat(run["start"]).timestamp()
        if (
            start + 0.001 < previous
            or current["samples"] <= prior["samples"]
            or current["initial_swapouts"] != prior["initial_swapouts"]
        ):
            raise ValueError("Missing or reordered guard observations")
        previous = start + run["elapsed_s"]
        prior = current
        batches.append(batch)
        files[str(path)] = digest(path)
    return {
        "scope": d.SPEC["scope"], "seal": digest(d.SEAL), "files": files,
        "runs": [b["guard"] for b in batches], **aggregate(batches),
    }


def verify():
    computed = collect()
    if computed != panel.read(d.RESULT):
        raise ValueError("Changed development results")
    print("verified", digest(d.RESULT), computed["passes"])
