from __future__ import annotations

import json
import random
from collections import defaultdict
from statistics import fmean

from scripts.synthesis_first_audio_v6.score import quantile, stats

from .guard import PLAN, write
from .study import FIXTURES, LOCK, ORDER, REFERENCE, RESULT, ROWS, WORKERS, fingerprint, require_slot, schedule, starts

LATENCY = "first_nonquiet_ms"
COMMON = (
    "first_ready_ms", "first_transfer_ms", LATENCY, "render_ms", "cpu_ms", "max_late_ms", "idle_ms",
    "queue_ms", "synthesis_ms",
)
SETUP = ("setup_ms", "setup_cpu_ms", "warm_ms", "cold_ms", "cold_render_ms", "cold_cpu_ms")


def verify_rows(rows):
    expected = schedule()
    if len(rows) != len(expected) or any(
        any(row.get(k) != v for k, v in job.items()) for row, job in zip(rows, expected, strict=True)
    ):
        raise ValueError("V7 requires every start and successor once in the registered order")


def criteria(*, first_delta_ms, interval, first_p95_ratio, first_misses, steady_misses,
             steady_mean, steady_tail, steady_cpu, steady_render):
    limits = PLAN["criteria"]
    ceiling = limits["steady_ratio_max"]
    return dict(
        first_saving=first_delta_ms <= -limits["first_mean_saving_ms_min"],
        first_uncertainty=interval[1] < limits["first_mean_delta_ci_upper_below_ms"],
        first_tail=first_p95_ratio <= limits["first_p95_ratio_max"],
        first_callbacks=first_misses <= limits["missed_first_ticks_max"],
        steady_callbacks=steady_misses <= limits["missed_steady_ticks_max"],
        steady_mean=steady_mean <= ceiling, steady_tail=steady_tail <= ceiling,
        steady_cpu=steady_cpu <= ceiling, steady_render=steady_render <= ceiling,
    )


def cluster_intervals(pairs, keys):
    settings = PLAN["contrasts"]
    by_start = defaultdict(list)
    for trial, baseline in pairs:
        by_start[trial["group"]].append((trial, baseline))
    strata = defaultdict(list)
    for i in sorted(by_start):
        values = [fmean(t[k] - b[k] for t, b in by_start[i]) for k in keys]
        strata[FIXTURES[(i * 5) % len(FIXTURES)][0]].append(values)
    rng = random.Random(settings["seed"])
    deltas = {k: [] for k in keys}
    for _ in range(settings["draws"]):
        sample = [d for group in strata.values() for d in rng.choices(group, k=len(group))]
        for k, values in zip(keys, zip(*sample, strict=True), strict=True):
            deltas[k].append(fmean(values))
    for values in deltas.values():
        values.sort()
    return {k: [quantile(values, q) for q in settings["interval"]] for k, values in deltas.items()}


def metric(pairs, key):
    a = [t[key] for t, _ in pairs]
    b = [r[key] for _, r in pairs]
    delta = [x - y for x, y in zip(a, b, strict=True)]
    x, y = stats(a), stats(b)
    return dict(trial=x, reference=y, mean_delta_ms=fmean(delta), faster=sum(v < 0 for v in delta),
                ratio=x["mean"] / y["mean"] if y["mean"] else None,
                p95_ratio=x["p95"] / y["p95"] if y["p95"] else None)


def outcomes(pairs):
    data = {key: metric(pairs, key) for key in COMMON}
    for key in ("missed_ticks", "idle_missed_ticks"):
        data[key] = {
            side: dict(total=sum(p[i][key] for p in pairs), requests=sum(p[i][key] > 0 for p in pairs))
            for i, side in enumerate(("trial", "reference"))
        }
    return data


def compare(rows, backend, trial, baseline):
    def select(arm):
        return {
            (r["backend"], r["group"], r["position"]): r for r in rows
            if r["arm"] == arm and backend in (r["backend"], "pooled")
        }

    a, b = select(trial), select(baseline)
    if a.keys() != b.keys() or len(a) != (ORDER["total"] // (3 if backend == "pooled" else 6)):
        raise ValueError("Missing paired worker")
    initial = [(a[k], b[k]) for k in a if k[2] == 0]
    later = [(a[k], b[k]) for k in a if k[2] != 0]
    first = outcomes(initial)
    steady = outcomes(later)
    startup = {key: metric(initial, key) for key in SETUP}
    setup_intervals = cluster_intervals(initial, (LATENCY, "setup_ms", "cold_ms", "cold_cpu_ms"))
    band = setup_intervals.pop(LATENCY)
    steady_intervals = cluster_intervals(later, (LATENCY, "render_ms", "cpu_ms"))
    gates = criteria(
        first_delta_ms=first[LATENCY]["mean_delta_ms"], interval=band,
        first_p95_ratio=first[LATENCY]["p95_ratio"],
        first_misses=first["missed_ticks"]["trial"]["total"],
        steady_misses=steady["missed_ticks"]["trial"]["total"],
        steady_mean=steady[LATENCY]["ratio"], steady_tail=steady[LATENCY]["p95_ratio"],
        steady_cpu=steady["cpu_ms"]["ratio"], steady_render=steady["render_ms"]["ratio"],
    )
    return dict(
        trial=trial, reference=baseline, first=first, steady=steady, startup=startup,
        first_interval_ms=band, startup_intervals_ms=setup_intervals, steady_intervals_ms=steady_intervals,
        criteria=gates, passed=all(gates.values()),
    )


def audit(rows, workers, reference):
    scheduled = list(starts())
    if len(workers) != len(scheduled) or any(
        any(w.get(k) != v for k, v in plan.items()) for w, plan in zip(workers, scheduled, strict=True)
    ):
        raise ValueError("Started worker ledger differs from the scheduled order")
    baseline = {(r["arm"], r["case"]): r for r in reference if r["repeat"] == 0 and r["arm"] in "AC"}
    mismatches = []
    threads = []
    clocks = []
    for row in rows:
        original = baseline[row["backend"], row["case"]]
        if any(row[key] != original[key] for key in ("voice", "kind", "style_speed", "engine_speed", "samples", "sha256")):
            mismatches.append([row["id"], row["position"]])
        worker = workers[row["id"]]
        main, warm, actual = worker["main_thread"], worker["warm_thread"], row["thread"]
        if (worker["thread"] != actual or main == actual or (warm == actual) != (row["arm"] == "W")
                or (warm == main) != (row["arm"] != "W")
                or worker["started_thread"] != (None if row["arm"] == "L" else actual)):
            threads.append([row["id"], row["position"]])
        if (not 0 <= row["queue_ms"] < row["render_ms"] or row["cpu_ms"] <= 0
                or not 0 < row["first_ready_ms"] <= row["first_transfer_ms"] <= row[LATENCY]
                or not row["position"] and row["cold_ms"] < row["setup_ms"] + row[LATENCY]):
            clocks.append([row["id"], row["position"]])
    probes = PLAN["cancellation"]
    events = [event for w in workers for event in w["interruptions"]]
    stages = all([e["mode"] for e in w["interruptions"]] ==
                 (probes["modes"] if w["group"] == probes["group"] else []) for w in workers)
    verified = sum(e["verified"] and e["in_c_run"] and e["muted"] and e["stale"] == 0 and e["recovered"]
                   for e in events)
    checks = dict(
        complete=all(w["completed"] == len(ORDER["case_offsets"]) and "failure" not in w for w in workers),
        same_worker=not threads, ordered=not clocks, pcm_and_speed=not mismatches,
        no_stalls=not any(r["stalls"] for r in rows),
        native_cancellations=stages and verified == len(events) == probes["count"],
    )
    return dict(
        checks=checks, mismatch_ids=mismatches, wrong_threads=threads, bad_clocks=clocks,
        stalls=sum(r["stalls"] for r in rows), probes=len(events), verified=verified,
        cancel_return_ms=stats([e["call_ms"] for e in events]),
        worker_release_ms=stats([e["released_ms"] for e in events]),
        stale_samples=sum(e["stale"] for e in events), matched=len(rows) - len(mismatches),
    )


def report(rows, workers, reference):
    verify_rows(rows)
    checks = audit(rows, workers, reference)
    settings = PLAN["contrasts"]
    groups = {
        group: {kind: compare(rows, group, *settings[kind]) for kind in ("primary", "thread_control", "prestart_only")}
        for group in settings["grouping"]
    }
    passed = all(checks["checks"].values()) and all(
        groups[key][kind]["passed"] for key in ORDER["backends"] for kind in ("primary", "thread_control")
    )
    return dict(
        rows=len(rows), starts=len(workers), first=sum(r["position"] == 0 for r in rows),
        audit=checks, groups=groups, passed=passed, promotion=False, physical_device=None, human_rating=None,
        asr_or_decoder=None, statistical_equivalence=None,
    )


def run():
    require_slot()

    def read(path):
        return [json.loads(line) for line in path.read_bytes().splitlines()]

    result = report(read(ROWS), read(WORKERS), read(REFERENCE / "records.jsonl"))
    write(RESULT, result | dict(hashes={p.name: fingerprint(p) for p in (LOCK, WORKERS, ROWS)}))
    print("V7 results", json.dumps(dict(passed=result["passed"], audit=result["audit"])), flush=True)
    for group, arms in result["groups"].items():
        primary = arms["primary"]
        print("V7 W/L", group, json.dumps(dict(
            first=primary["first"][LATENCY], interval=primary["first_interval_ms"],
            misses=primary["first"]["missed_ticks"], gates=primary["criteria"],
        )), flush=True)


if __name__ == "__main__":
    run()
