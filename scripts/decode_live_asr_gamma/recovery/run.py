from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import signal
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import decode_live_asr_panel as panel
from spoken_reasoning import digest, write_json

from .. import design as d
from .. import receipts, report, study
from . import policy as p


def result_path(phase):
    return p.ROOT / (phase + ".json")


def check_guard(log, peak):
    start, end = p.window(log["stage"])
    began = datetime.fromisoformat(log["start"])
    sampled = max(log["sampled_peak_mib"] * 2**20, log["sum_rss_bytes"])
    elapsed = log["elapsed_s"]
    if (
        log["status"] != 0
        or log["stop"] is not None
        or datetime.fromisoformat(log["end"]) != end
        or not start <= began < end
        or not 0 < elapsed < (end - began).total_seconds()
        or not 0 < log["sum_rss_bytes"] == sum(log["rss_at_peak_bytes"])
        or min(peak, log["supervisor_bytes"], log["sampled_peak_mib"]) <= 0
        or not 0 <= log["swap_growth_mib"] <= p.LIMITS["swap_growth_mib"]
        or p.stop_reason(
            log["min_available_gib"],
            log["pressure"],
            log["min_swap_free_mib"],
            log["swap_growth_mib"],
            sampled + log["supervisor_bytes"],
            (end - began).total_seconds() - elapsed,
        )
        or max(sampled, peak) + log["supervisor_bytes"] >= p.LIMITS["max_mib"] * 2**20
    ):
        raise ValueError("Invalid replication resources")


def check(phase, block, arm, meta, rows):
    if p.retained(phase, block, arm):
        raise ValueError("Refusing to rewrite a completed control")
    guard = meta["guard"]
    if (
        set(meta) != {"guard", "warmup", "process_cpu_ms", "peak", "paced", "rows_digest", "replication"}
        or (guard["stage"], guard["block"], guard["arm"]) != (phase, block, arm)
        or meta["replication"] != digest(p.SEAL)
        or meta["rows_digest"] != panel.signature(rows)
        or meta["paced"] != []
    ):
        raise ValueError("Wrong replication or batch")
    check_guard(guard, meta["peak"])
    startup = meta["warmup"]
    if (
        set(startup) != {"launch_ms", "warmup_ms", "ready_ms", "ready_cpu_ms"}
        or not receipts.valid_ms(startup)
        or min(startup.values()) <= 0
        or not math.isclose(startup["launch_ms"] + startup["warmup_ms"], startup["ready_ms"])
        or startup["ready_cpu_ms"] + sum(r["ms"]["cpu"] for r in rows) > meta["process_cpu_ms"] + 0.01
    ):
        raise ValueError("Missing startup or CPU time")
    for row, expected in zip(rows, d.block_rows(phase, block), strict=True):
        receipts.check_row(row, expected, phase, arm)


def read(phase, block, arm):
    if p.retained(phase, block, arm):
        return receipts.load(phase, block, arm)
    path = p.path(phase, block, arm)
    with path.open() as stream:
        meta = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    check(phase, block, arm, meta, rows)
    return meta, rows


def batch(phase, block, arm, guard):
    dest = p.path(phase, block, arm)
    interrupted = dest.with_suffix(".interrupted.json")
    if interrupted.exists():
        raise ValueError("No further replication attempts")
    if p.retained(phase, block, arm) or dest.exists():
        read(phase, block, arm)
        return
    guard.require()
    rows = d.block_rows(phase, block)
    seconds = sum(r["stop"] - r["start"] for r in rows) / panel.SR
    if guard.remaining < (seconds + 55 if arm == p.CHOSEN else 120):
        raise SystemExit("Insufficient time for another complete block")
    write_json(interrupted, {"phase": phase, "block": block, "arm": arm, "stop": "incomplete"})
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "batch.json"
        log = study.supervise(phase, block, arm, path, guard)
        write_json(interrupted, log)
        if log["stop"] or log["status"]:
            raise SystemExit("Preserving interrupted replication")
        meta = panel.read(path)
    rows = meta.pop("rows")
    meta.update(guard=log, rows_digest=panel.signature(rows), replication=digest(p.SEAL))
    check(phase, block, arm, meta, rows)
    with dest.open("x") as stream:
        for item in [meta, *rows]:
            stream.write(panel.encode(item) + "\n")
    interrupted.unlink()


def results(phase):
    files = {}
    runs = []
    records = defaultdict(list)
    for block, arm in d.order(phase, p.CHOSEN):
        meta, rows = read(phase, block, arm)
        path = p.path(phase, block, arm)
        files[str(path)] = digest(path)
        runs.append(
            meta["guard"]
            | meta["warmup"]
            | {
                "worker_peak_bytes": meta["peak"],
                "process_cpu_ms": meta["process_cpu_ms"],
                "original_control": p.retained(phase, block, arm),
            }
        )
        records[arm].extend(rows)
    out = report.compare(records, runs, [])
    report.expected(phase, out["systems"])
    gate = out["gates"][p.CHOSEN]
    gate["paced_output_parity"] = None
    gate["promotion"] = gate["general"] and report.previous_parity(p.CHOSEN)
    return out | {
        "stage": phase,
        "chosen_before_stage": p.CHOSEN,
        "designation": p.SPEC["designation"] if phase == d.HELD else "external_transfer_after_replication",
        "interruption": panel.read(p.INTERRUPTION),
        "replication": digest(p.SEAL),
        "seal": digest(d.SEAL),
        "development": digest(d.result(d.DEV)),
        "confirmation": digest(result_path(d.HELD)) if phase == d.EXTERNAL else None,
        "exposure": digest(d.hcrc.DATA if phase == d.EXTERNAL else d.exposure.OUT),
        "files": files,
        "runs": runs,
        "paced": [],
        "paired_digests": {"controls": report.parity(records["live"], records["default"])},
    }


def verify(phase):
    qualify(phase)
    value = results(phase)
    if value != panel.read(result_path(phase)):
        raise ValueError("Changed replication results")
    return value


def qualify(phase):
    if phase not in p.PHASES:
        raise ValueError("No new development pass")
    if phase == d.EXTERNAL and verify(d.HELD)["selected"] != p.CHOSEN:
        raise ValueError("Transfer blocked by confirmation")


def run(phase):
    p.authorize(phase)
    p.confirm()
    qualify(phase)
    if result_path(phase).exists():
        return verify(phase)
    d.inputs(phase)
    guard = p.Guard()
    guard.start()
    if phase == d.EXTERNAL:
        d.hcrc.check_sources(guard.require)
    for block, arm in d.order(phase, p.CHOSEN):
        batch(phase, block, arm, guard)
    write_json(result_path(phase), results(phase))
    return verify(phase)


def display(result):
    print(result["designation"], result["stage"], result["selected"], digest(result_path(result["stage"])))
    print(result["gates"][p.CHOSEN])
    for arm, sections in result["systems"].items():
        main = sections["main"]
        print(
            arm,
            "WER edge short filler median p95",
            *[round(main["rates"][name], 4) for name in ("wer", "edge", "short", "filler")],
            *[round(main["ms"]["ready"][name], 2) for name in ("median", "p95")],
            main["status"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "check"))
    parser.add_argument("phase", choices=p.PHASES)
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, p.LIMITS["nice"])
    if args.action == "run":
        signal.signal(signal.SIGTERM, study.stop)
        with panel.SEAL.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            display(run(args.phase))
    else:
        p.confirm()
        d.inputs(args.phase)
        display(verify(args.phase))
