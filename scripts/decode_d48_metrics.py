from __future__ import annotations

from bisect import bisect_right
from statistics import median

from scripts import decode_d45_results as audit
from scripts.decode_d48_lane import CAPACITY, SIZES, STAGES
from scripts.reasoning_audio_repair.common import require


ORDER = ("serial", "serial", "worker", "worker", "serial", "worker", "serial", "serial", "worker")
PAIRS = ((1, 2), (4, 3), (6, 5), (7, 8))
TICK = 80_000_000
DUE = tuple(i * TICK for i in range(1, 63)) + (4_980_000_000,)
GAPS = tuple(b - a for a, b in zip(DUE[:-1], DUE[1:], strict=True))
COMPLETION = ("foreground", "asr", "both")
FIELDS = (
    "start_late", "foreground", "admission_from_due", "asr_wait", "asr_call", "asr_thread_cpu",
    "foreground_completion", "asr_completion", "both_completion",
)


def stages(trace):
    lane = trace["lane"]
    events = lane["stages"]
    require(set(events) == set(STAGES), "asr_lifecycle")
    for name in STAGES:
        start, end, cpu = events[name]
        require(all(type(n) is int for n in (start, end, cpu)) and start <= end and cpu >= 0
                and end - start <= trace["asr_" + ("setup" if name == "load" else name) + "_ns"], "stage_time")
    load, begin, finish, close = (events[name] for name in STAGES)
    require(-trace["setup_to_capture_ns"] <= load[0] <= load[1] <= begin[0] <= begin[1] <= 0, "setup_order")
    audit.preview.numbers(lane, "drain_begin_ns drained_ns")
    require(trace["finish_begin_ns"] <= lane["drain_begin_ns"] <= lane["drained_ns"] <= finish[0]
            <= finish[1] <= trace["recognized_ns"] <= trace["cue_ns"]
            <= close[0] <= close[1] <= trace["closed_ns"], "terminal_order")
    return {"owner_" + name: end - start for name, (start, end, _) in events.items()}


def clocks(trace, pcm):
    lane, arm = trace["lane"], trace["arm"]
    worker = arm == "worker"
    audit.match(lane, arm=arm, released=True, completed=len(DUE), pcm_sha256=pcm, origin="capture",
                separate_thread=worker, joined=worker)
    require(arm in ("serial", "worker") and audit.preview.digest(lane["words_sha256"])
            and "failure" not in lane and type(lane["peak_reserved"]) is int
            and 1 <= lane["peak_reserved"] <= (CAPACITY if worker else 1), "lane_state")
    ns = stages(trace)
    values = {name: [] for name in FIELDS}
    ends, inflight, sizes = [], [], []
    for i, (due, block, call) in enumerate(zip(DUE, trace["blocks"], lane["calls"], strict=True)):
        front, done, api = block
        admit, start, end, cpu = call
        require(all(type(n) is int for n in (*block, *call)) and due <= front <= admit <= done
                and admit <= start <= end and cpu >= 0 and (not ends or ends[-1] <= start), "lane_order")
        require(worker or (end <= done and end - start <= api), "serial_overlap")
        first = bisect_right(ends, admit)
        inflight.append(i + 1 - first)
        sizes.append(4 * sum(SIZES[first:i + 1]))
        ends.append(end)
        times = (front - due, done - front, admit - due, start - admit, end - start, cpu,
                 done - due, end - due, max(end, done) - due)
        for name, value in zip(FIELDS, times, strict=True):
            values[name].append(value)
    require(max(inflight) <= lane["peak_reserved"] and ends[-1] <= lane["drained_ns"], "undrained_lane")
    counts = {
        "peak_inflight": max(inflight), "peak_inflight_pcm_bytes": max(sizes),
        "peak_reserved": lane["peak_reserved"], "pending_at_drain": len(ends) - bisect_right(ends, lane["drain_begin_ns"]),
    }
    for name in ("start_late", "foreground", "asr_wait", "asr_call", *(k + "_completion" for k in COMPLETION)):
        ordered = sorted(values[name])
        counts[name + "_over_80ms"] = sum(v > TICK for v in ordered)
        ns[name + "_p50"] = median(ordered)
        ns[name + "_p95"] = ordered[(len(ordered) * 95 - 1) // 100]
        ns[name + "_max"] = ordered[-1]
    for name in COMPLETION:
        deltas = [v - gap for v, gap in zip(values[name + "_completion"][:-1], GAPS, strict=True)]
        counts[name + "_missed_next"] = sum(d > 0 for d in deltas)
        ns[name + "_max_next_overrun"] = max(0, max(deltas))
    audit.preview.numbers(trace, "turn_wall_ns foreground_thread_cpu_ns turn_cpu_ns capture_cpu_ns", 1)
    require(trace["turn_cpu_ns"] >= trace["capture_cpu_ns"] and trace["turn_wall_ns"] >=
            trace["setup_to_capture_ns"] + trace["request_ns"] + trace["delivery"]["wall_ns"], "turn_time")
    ns.update(
        max_full_tick_foreground=max(values["foreground"][:-1]),
        owner_push=sum(values["asr_call"]), owner_push_thread_cpu=sum(values["asr_thread_cpu"]),
        owner_active=sum(values["asr_call"]) + sum(ns["owner_" + name] for name in STAGES),
        owner_active_thread_cpu=sum(values["asr_thread_cpu"]) + sum(v[2] for v in lane["stages"].values()),
        final_call_outstanding=max(0, ends[-1] - trace["finish_begin_ns"]),
        terminal_drain=lane["drained_ns"] - lane["drain_begin_ns"],
        foreground_thread_cpu=trace["foreground_thread_cpu_ns"], capture_wall=trace["closed_ns"],
        turn_wall=trace["turn_wall_ns"],
    )
    ns.update({"tail_" + k: v[-1] for k, v in values.items()})
    return counts, ns, values | {"inflight": inflight}


def observation(trace, timing, pcm):
    counts, ns, blocks = clocks(trace, pcm)
    control = timing["ns"]
    for name, value in control.items():
        key = name.replace("asr_", "api_")
        require(key not in ns or ns[key] == value, "metric_collision")
        ns[key] = value
    require(timing["over_80ms"] == counts["foreground_over_80ms"]
            and timing["late_starts_over_80ms"] == counts["start_late_over_80ms"]
            and ns["max_lateness"] == ns["start_late_max"], "foreground_clocks")
    for name in ("max_queued_behind_current", "max_pending_after_push"):
        counts[name] = timing[name]
    return {
        "arm": trace["arm"], "index": trace["index"], "mode": trace["mode"],
        "offer_after": timing["offer_after"], "words_sha256": trace["lane"]["words_sha256"],
        "counts": counts, "ns": ns,
    }, blocks


def summary(rows):
    require(len(rows) == len(ORDER), "turn_count")
    for index, (row, arm) in enumerate(zip(rows, ORDER, strict=True)):
        audit.match(row, index=index, mode="preview", arm=arm, words_sha256=rows[0]["words_sha256"])
    pairs = []
    for a, b in PAIRS:
        pairs.append({
            "indices": [a, b],
            "worker_minus_serial_ns": audit.difference(rows[b]["ns"], rows[a]["ns"]),
            "worker_minus_serial_counts": audit.difference(rows[b]["counts"], rows[a]["counts"]),
        })
    medians, totals = {}, {}
    for arm in ("serial", "worker"):
        group = [row for row in rows[1:] if row["arm"] == arm]
        medians[arm] = {k: median(row["ns"][k] for row in group) for k in rows[0]["ns"]}
        totals[arm] = {k: sum(row["ns"][k] for row in group) for k in ("turn_cpu", "turn_wall", "capture_cpu", "capture_wall")}
    ready = [p["worker_minus_serial_ns"]["end_to_ready"] for p in pairs]
    workers = [r["ns"] for r in rows[1:] if r["arm"] == "worker"]
    gates = {
        "foreground": all(w["max_full_tick_foreground"] <= TICK for w in workers),
        "late_start": all(w["max_lateness"] <= TICK for w in workers),
        "lower_peak_lateness": all(p["worker_minus_serial_ns"]["max_lateness"] < 0 for p in pairs),
        "median_ready": median(ready) <= 40_000_000,
        "worst_ready": max(ready) <= TICK,
        "cpu": 10 * totals["worker"]["turn_cpu"] <= 11 * totals["serial"]["turn_cpu"],
        "stall": all(row["ns"]["projected_stall"] == 0 for row in rows),
    }
    return {
        "first": rows[0], "warm": rows[1:], "paired": pairs, "warm_median_ns": medians, "warm_total_ns": totals,
        "paired_ready_median_ns": median(ready), "paired_ready_worst_ns": max(ready),
        "gates": gates, "foreground_screen": all(gates.values()),
    }
