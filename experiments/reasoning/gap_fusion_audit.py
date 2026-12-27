import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from reasoning_floor_guard import environment, pressure, swap
from reasoning_gap_data import checked, digest, require, write_json
from reasoning_gap_external_metric import distribution
from reasoning_gap_external_score import references
from reasoning_gap_fusion_data import PREDICTIONS, RESULT
from reasoning_gap_fusion_guard import state
from reasoning_gap_fusion_study import (
    ARMS,
    contrast,
    evaluate,
    locked,
    subsets,
    summary,
)
from reasoning_gap_guard import memory, stamp, utc

REPORT = Path(__file__).with_suffix(".json")


def audit():
    checked(
        PREDICTIONS, "8c840271418bdfaa0edcc4c10a446e9e6aba5ddb29fde9146381ea266f36d9e2"
    )
    checked(RESULT, "d89efffa3b4932db374b58b3b19d7687202412608360d5f014f50f973077009e")
    clips, data, assignment, predictions, _ = locked()
    refs, _ = references(clips)
    prior = json.loads(RESULT.read_bytes())["datasets"]
    packet_counts = {c.key: c.samples * 16000 // c.rate // 512 for c in clips}
    outputs = {}
    for name, keys in subsets(data, assignment).items():
        if name not in (
            "primary",
            "transfer",
            "general",
            "fdb",
            "primary_accented",
            "primary_short_turns",
        ):
            continue
        stats = {
            a: [evaluate(a, k, data, refs, predictions) for k in keys] for a in ARMS
        }
        for a, v in stats.items():
            require(summary(v) == prior[name]["policies"][a], "Changed original score")
        checks = sum(t <= data[k].duration for k in keys for t in data[k].trace.shared)

        def calls(a, keys=keys, checks=checks):
            if a == "smart":
                return sum(data[k].calls for k in keys)
            if a.startswith(("fixed_", "gamma_", "raw_")) or a in (
                "short",
                "burst_fit",
            ):
                return 0
            if a == "fast_veto":
                return sum(
                    x.count >= 32 and t <= data[k].duration
                    for k in keys
                    for t, x in zip(data[k].trace.shared, data[k].features, strict=True)
                )
            return checks

        paired = {}
        for arm in ("smart_fit", "free_fusion"):
            charged = [
                evaluate(arm, k, data, refs, predictions, minimum=8) for k in keys
            ]
            waits = [
                w * 32
                for k in keys
                for t, w in zip(data[k].trace.shared, predictions[k][arm], strict=True)
                if t <= data[k].duration
            ]
            paired[arm] = {
                "wait_ms": distribution(waits),
                "charged_32ms": summary(charged),
                "unchanged_with_charge": stats[arm] == charged,
                "versus": {
                    a: contrast(assignment, keys, stats[arm], stats[a])
                    for a in (
                        "fixed_608",
                        "short",
                        "smart",
                        "smart_burst_rule",
                        "smart_burst_search",
                        "fusion",
                        "smart_fit",
                    )
                    if a != arm
                },
            }
        outputs[name] = {
            "paired": paired,
            "original_smart_calls": {a: calls(a) for a in ARMS},
            "packets": sum(packet_counts[k] for k in keys),
            "estimated_smart_seconds_original": {
                a: calls(a) * 0.020825078962905955 for a in ARMS
            },
        }
    write_json(
        REPORT,
        {
            "post_hoc": True,
            "estimate": "original_Smart_calls_times_prior_measured_20.825ms_excludes_frontend_and_policy",
            "original_sha256": digest(RESULT),
            "lock_sha256": digest(PREDICTIONS),
            "script_sha256": digest(Path(__file__)),
            "panels": outputs,
        },
    )
    print(digest(REPORT), flush=True)


def supervise(start, end):
    require(start <= time.time() < end, "Outside slot")
    used, initial = state()
    time.sleep(5)
    low, after = state()
    require(
        low <= used and initial["swapouts"] == after["swapouts"] and time.time() < end,
        "Swap or time",
    )
    peak = growth = 0
    started = time.monotonic()
    child = subprocess.Popen(
        [sys.executable, "-B", __file__, *sys.argv[1:]],
        env=environment() | {"GAP_AUDIT": str(os.getpid())},
        stdin=subprocess.DEVNULL,
    )
    try:
        while child.poll() is None:
            try:
                peak = max(peak, memory(child.pid) + memory(os.getpid()))
            except OSError:
                if child.poll() is not None:
                    break
                raise
            value, free = swap()
            low = min(low, value)
            growth = max(growth, value - low)
            require(
                peak < 150
                and growth < 8
                and free >= 500
                and pressure() == 1
                and time.time() < end,
                "Guard stop",
            )
            try:
                child.wait(timeout=0.02)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3)
        print(
            json.dumps(
                {
                    "end_utc": stamp(),
                    "initial": initial,
                    "peak_combined_mib": peak,
                    "swap_growth_mib": growth,
                    "elapsed_s": time.monotonic() - started,
                    "exit": child.returncode,
                }
            )
        )
    require(child.returncode == 0, "Failed audit")


if __name__ == "__main__":
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if os.environ.get("GAP_AUDIT") == str(os.getppid()):
        audit()
    else:
        supervise(*map(utc, sys.argv[1:]))
