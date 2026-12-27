from __future__ import annotations

import json
import math
import re

import decode_live_asr_panel as panel
import decode_live_asr_report as original
from spoken_reasoning import digest, encode

from . import design as d
from . import diagnostics, timing

ROW_KEYS = {
    "id",
    "kind",
    "team",
    "samples",
    "text_digest",
    "output_digest",
    "ms",
    "costs",
    "status",
    "counts",
    "edits",
    "positions",
}
EDIT_KEYS = set(diagnostics.edits(["example"], []))
STATES = {"ok", "empty", "unsupported", "over_window", "no_ticks", "no_path", "invalid"}


def valid_ms(ms):
    return all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in ms.values())


def check_time(record, samples, *, paced, stream):
    clock, work = record["ms"], record["costs"]
    original.check_times(clock)
    if (
        set(work) != set(timing.DETAILS + timing.BILLING)
        or not valid_ms({k: v for k, v in work.items() if k != "paced"})
        or work["paced"] is not paced
        or not math.isclose(clock["ready"], work["text_ready"] + work["alignment"], abs_tol=1e-4)
        or not 0 < work["text_ready"] <= clock["ready"] + 1e-4
        or not 0 < work["service"] <= clock["wall"] + 1e-4
        or work["slowest_push"] > work["push"]
        or any(type(work[k]) is not int for k in ("frames", "slow_frames", "native_intervals"))
        or (not stream and work["native_intervals"])
        or work["slow_frames"] > work["frames"]
        or work["frames"] != ((samples + 511) // 512 if stream else 0)
        or clock["tail"] > clock["max_backlog"]
    ):
        raise ValueError("Missing speech or alignment latency")
    if stream:
        if not math.isclose(work["service"], work["push"] + work["begin"] + clock["flush"], abs_tol=1e-4):
            raise ValueError("Uncharged streaming work")
        if paced and not math.isclose(clock["wall"] - samples / 16, clock["ready"], abs_tol=1e-4):
            raise ValueError("Wrong paced endpoint clock")
    elif clock["ready"] != clock["wall"] or clock["wall"] != work["service"] or work["alignment"]:
        raise ValueError("Wrong baseline timing")


def check_row(r, spec, phase, arm):
    keys = ROW_KEYS.copy()
    c = r["counts"]
    original.check_counts(c)
    if arm in d.CLOCKS:
        keys.add("character_both")
        if (
            r["status"] not in STATES
            or c["invalid_intervals"]
            or not 0 <= r["character_both"] <= c["matched"]
            or (r["status"] == "ok") != (not c["missing_clock"] and not c["empty"])
            or (r["status"] != "ok" and c["alignment_count"])
        ):
            raise ValueError("Unreported clock failure")
    elif r["status"] != ("control" if arm in d.CONTROLS else "text_only"):
        raise ValueError("Wrong control")
    if phase == d.EXTERNAL:
        keys.add("local")
        other = r["local"]
        if (
            set(other) != {"references", "matches", "predictions"}
            or not 0 <= other["matches"] <= other["references"] <= c["ref"]
            or not other["matches"] <= other["predictions"] <= c["hyp"]
        ):
            raise ValueError("Wrong supplementary filler counts")
    if (
        set(r) != keys
        or set(r["edits"]) != EDIT_KEYS
        or any(r[k] != spec[k] for k in ("id", "kind", "team"))
        or r["samples"] != spec["stop"] - spec["start"]
        or any(not re.fullmatch(r"[0-9a-f]{64}", r[k]) for k in ("text_digest", "output_digest"))
    ):
        raise ValueError("Wrong clip identity or unexpected fields")
    diagnostics.verify_edits(c, r["edits"])
    diagnostics.verify_positions(c, r["positions"])
    check_time(r, r["samples"], paced=phase != d.DEV and arm in d.CLOCKS, stream=arm not in d.CONTROLS)


def check(phase, block, arm, meta, rows):
    guard = meta["guard"]
    if (
        (guard["stage"], guard["block"], guard["arm"]) != (phase, block, arm)
        or set(meta) != {"stage_seal", "rows_digest", "guard", "warmup", "process_cpu_ms", "peak", "paced"}
        or meta["stage_seal"] != digest(d.SEAL)
        or meta["rows_digest"] != panel.signature(rows)
    ):
        raise ValueError("Unrecognized batch")
    original.check_guard(guard, meta["peak"])
    launch = meta["warmup"]
    if (
        set(launch) != {"launch_ms", "warmup_ms", "ready_ms", "ready_cpu_ms"}
        or not valid_ms(launch)
        or min(launch.values()) <= 0
        or not math.isclose(launch["launch_ms"] + launch["warmup_ms"], launch["ready_ms"])
        or launch["ready_cpu_ms"] + sum(r["ms"]["cpu"] for r in rows) > meta["process_cpu_ms"] + 0.01
    ):
        raise ValueError("Wrong startup or CPU accounting")
    expected = d.block_rows(phase, block)
    for row, item in zip(rows, expected, strict=True):
        check_row(row, item, phase, arm)
    audit = [x for x in expected if x["kind"] != "brief"][:2] if phase == d.DEV and arm in d.CLOCKS else []
    for item, replay in zip(audit, meta["paced"], strict=True):
        if (
            set(replay) != {"ms", "costs", "id", "same_text", "same_output"}
            or replay["id"] != item["id"]
            or type(replay["same_text"]) is not bool
            or type(replay["same_output"]) is not bool
            or (replay["same_output"] and not replay["same_text"])
        ):
            raise ValueError("Wrong pacing probe")
        check_time(replay, item["stop"] - item["start"], paced=True, stream=True)


def save(phase, block, arm, payload, guard):
    meta = {k: v for k, v in payload.items() if k != "rows"}
    rows = payload["rows"]
    meta.update(stage_seal=digest(d.SEAL), rows_digest=panel.signature(rows), guard=guard)
    check(phase, block, arm, meta, rows)
    with d.receipt(phase, block, arm).open("x") as f:
        for item in [meta, *rows]:
            f.write(encode(item) + "\n")


def load(phase, block, arm):
    with d.receipt(phase, block, arm).open() as stream:
        meta = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    check(phase, block, arm, meta, rows)
    return meta, rows
