from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime

import decode_live_asr_panel as panel
from decode_live_asr_metrics import distribution
from spoken_reasoning import digest

from ..receipts import valid_ms
from . import design as d

METRICS = (
    "ready",
    "wall",
    "cpu",
    "backlog",
    "wait",
    "last_push_lag",
    "callback",
    "delivery_lag",
    "after_decision",
    "service",
    "begin",
    "push",
    "slowest_push",
    "flush",
    "align",
    "stop",
)
ROW = {
    "id",
    "team",
    "kind",
    "status",
    "error",
    "native_status",
    "text_digest",
    "output_digest",
    "raw_text_digest",
    "samples",
    "consumed",
    "accepted",
    "frames",
    "peak_pending_samples",
    "stalls",
    "ms",
}


def check_row(observed, expected):
    times = observed["ms"]
    n = expected["stop"] - expected["start"]
    frames = (n + 511) // 512
    ok = observed["status"] == "ok"
    if (
        set(observed) != ROW
        or set(times) != set(METRICS)
        or not valid_ms(times)
        or not all(observed[k] == expected[k] for k in ("id", "team", "kind"))
        or observed["samples"] != n
        or not 0 <= observed["consumed"] <= n
        or not 0 <= observed["stalls"] <= observed["frames"] <= observed["accepted"] <= frames
        or not 0 <= observed["peak_pending_samples"] <= n
        or not math.isclose(times["wall"] - n / 16, times["ready"], abs_tol=1e-4)
        or not math.isclose(
            times["service"], sum(times[k] for k in ["begin", "push", "flush", "align"]), abs_tol=1e-4
        )
        or times["backlog"] < max(times["last_push_lag"], times["wait"])
        or times["slowest_push"] > times["push"]
        or times["cpu"] <= 0
        or (observed["text_digest"] is not None) != ok
        or (observed["output_digest"] is not None) != ok
        or any(
            observed[k] is not None and not re.fullmatch("[a-f0-9]{64}", observed[k])
            for k in ("text_digest", "output_digest", "raw_text_digest")
        )
    ):
        raise ValueError("Invalid pilot receipt")
    if ok and (
        observed["native_status"] != "ok"
        or observed["error"] is not None
        or observed["consumed"] != n
        or observed["frames"] != frames
        or times["last_push_lag"] > times["ready"]
        or observed["raw_text_digest"] != observed["text_digest"]
    ):
        raise ValueError("Unreported decline, stale text or missing work")


def validate(record, block, arm):
    guard = record["guard"]
    rows = record["rows"]
    launch = record["startup"]
    if (
        set(record)
        != {
            "guard",
            "startup",
            "rows",
            "warmup",
            "adapter_counts",
            "process_cpu_ms",
            "peak",
            "seal",
            "fingerprint",
        }
        or guard["block"] != block
        or guard["arm"] != arm
        or record["seal"] != digest(d.SEAL)
        or record["fingerprint"] != panel.signature(rows)
        or record["adapter_counts"] != dict(Counter([record["warmup"], *(x["status"] for x in rows)]))
    ):
        raise ValueError("Pilot identity mismatch")
    start = datetime.fromisoformat(guard["start"])
    remaining = (d.END - start).total_seconds() - guard["elapsed_s"]
    sampled = max(guard["sampled_peak_mib"] * 2**20, guard["sum_rss_bytes"])
    if (
        guard["status"] != 0
        or guard["stop"] is not None
        or datetime.fromisoformat(guard["end"]) != d.END
        or not d.START <= start < d.END
        or not guard["elapsed_s"] > 0
        or not 0 < guard["sum_rss_bytes"] == sum(guard["rss_at_peak_bytes"])
        or min(guard["supervisor_bytes"], guard["sampled_peak_mib"], record["peak"]) <= 0
        or not 0 <= guard["swap_growth_mib"] <= d.policy.LIMITS["swap_growth_mib"]
        or d.policy.stop_reason(
            guard["min_available_gib"],
            guard["pressure"],
            guard["min_swap_free_mib"],
            guard["swap_growth_mib"],
            sampled + guard["supervisor_bytes"],
            remaining,
        )
        or max(sampled, record["peak"]) + guard["supervisor_bytes"] >= d.policy.LIMITS["max_mib"] * 2**20
    ):
        raise ValueError("Invalid CPU pilot guard")
    if (
        not valid_ms(launch)
        or min(launch.values()) <= 0
        or not launch["load_ms"] < launch["ready_ms"]
        or launch["cpu_ms"] + sum(r["ms"]["cpu"] for r in rows) > record["process_cpu_ms"] + 0.01
        or launch["ready_ms"] + sum(r["ms"]["wall"] for r in rows) > guard["elapsed_s"] * 1000
    ):
        raise ValueError("Unverified startup or run costs")
    for row, expected in zip(rows, d.rows(block), strict=True):
        check_row(row, expected)


def summarize(rows, targets):
    if not rows or [r["id"] for r in rows] != [t["id"] for t in targets]:
        raise ValueError("Expected a paired trial")

    def take(field):
        return sum(r[field] for r in rows)

    times = {k: distribution([r["ms"][k] for r in rows]) for k in METRICS}
    times["from_lexical_end"] = distribution([r["ms"]["ready"] + panel.PAD / 16 for r in rows])
    return {
        "n": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "audio_s": take("samples") / panel.SR,
        "frames": take("frames"),
        "stalls": take("stalls"),
        "raw_text_matches": sum(
            x["raw_text_digest"] == r["text_digest"] for x, r in zip(rows, targets, strict=True)
        ),
        "text_matches": sum(x["text_digest"] == r["text_digest"] for x, r in zip(rows, targets, strict=True)),
        "word_clock_matches": sum(
            x["output_digest"] == r["output_digest"] for x, r in zip(rows, targets, strict=True)
        ),
        "nonmatching_ids": [
            x["id"] for x, r in zip(rows, targets, strict=True) if x["output_digest"] != r["output_digest"]
        ],
        "cpu_per_audio": times["cpu"]["total"] / (take("samples") / 16),
        "peak_pending_ms": distribution([r["peak_pending_samples"] / 16 for r in rows]),
        "ms": times,
    }


def screen(base, candidate):
    gate = d.SPEC["selection"]
    parity = all(
        x["all"]["word_clock_matches"] == x["all"]["text_matches"] == x["all"]["n"] for x in (base, candidate)
    )

    def ratio(group, name, key):
        previous = base[group]["ms"][name][key]
        return candidate[group]["ms"][name][key] / previous if previous > 0 else None

    ratios = {
        "all_cpu": ratio("all", "cpu", "total"),
        "main_p95_backlog": ratio("main", "backlog", "p95"),
        "main_median_ready": ratio("main", "ready", "median"),
        "main_p95_ready": ratio("main", "ready", "p95"),
    }
    checks = {
        name: value is not None and value <= gate["max_" + name + "_ratio"] for name, value in ratios.items()
    }
    return {
        "exact_parity": parity,
        "ratios": ratios,
        "tests": checks,
        "pass": parity and all(checks.values()),
    }


def subset(items, name):
    if name == "all":
        return items
    if name in {"brief", "long"}:
        return [x for x in items if x["kind"] == name]
    if name == "main":
        return [x for x in items if x["kind"] != "brief"]
    raise ValueError("Unknown group")


def changes(paired, trial):
    metrics = {}
    for key in ("cpu", "ready", "wait", "backlog", "service", "slowest_push", "flush", "align"):
        values = [t["ms"][key] - b["ms"][key] for b, t in zip(paired, trial, strict=True)]
        metrics[key] = distribution(values) | {
            "increased": sum(value > 0 for value in values),
            "worst_id": paired[values.index(max(values))]["id"],
        }
    return metrics


def collect():
    batches = []
    systems = {}
    observations = {}
    files = {}
    previous_end = d.START.timestamp()
    for block, arm in d.cases():
        path = d.path(block, arm)
        batch = panel.read(path)
        validate(batch, block, arm)
        start = datetime.fromisoformat(batch["guard"]["start"]).timestamp()
        if start + 0.001 < previous_end:
            raise ValueError("Overlapping or reordered CPU batches")
        previous_end = start + batch["guard"]["elapsed_s"]
        files[str(path)] = digest(path)
        batches.append(batch)
    targets = d.rows(0) + d.rows(1)
    for arm in d.ORDER:
        runs = [r for r in batches if r["guard"]["arm"] == arm]
        rows = [x for r in runs for x in r["rows"]]
        observations[arm] = rows
        result = {}
        for name in ("all", "main", "brief", "long"):
            selected = subset(rows, name)
            result[name] = summarize(selected, subset(targets, name))
            if arm != "control":
                result[name]["change_ms"] = changes(subset(observations["control"], name), selected)
        result["startup"] = [b["startup"] for b in runs]
        result["worker_cpu_s"] = sum(r["process_cpu_ms"] for r in runs) / 1000
        result["peak_mib"] = max(
            max(b["guard"]["sampled_peak_mib"], b["peak"] / 2**20, b["guard"]["sum_rss_bytes"] / 2**20)
            + b["guard"]["supervisor_bytes"] / 2**20
            for b in runs
        )
        systems[arm] = result
    return {
        "scope": d.SPEC["scope"],
        "seal": digest(d.SEAL),
        "files": files,
        "systems": systems,
        "gates": {arm: screen(systems["control"], systems[arm]) for arm in d.ORDER[1:]},
        "runs": [b["guard"] for b in batches],
    }


def verify():
    out = collect()
    if out != panel.read(d.RESULT):
        raise ValueError("Changed pilot report")
    print("verified", digest(d.RESULT))
    for arm, result in out["systems"].items():
        main = result["main"]["ms"]
        print(
            arm,
            "clock matches, CPU seconds, median, p95, p95 backlog",
            result["all"]["word_clock_matches"],
            round(result["all"]["ms"]["cpu"]["total"] / 1e3, 3),
            *[round(main["ready"][k], 2) for k in ("median", "p95")],
            round(main["backlog"]["p95"], 2),
            out["gates"].get(arm),
        )
