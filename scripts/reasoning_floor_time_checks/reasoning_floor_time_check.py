from __future__ import annotations

import fcntl
import json
import os
import resource
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from guard_spoken_reasoning import environment
from reasoning_floor_guard import ROOT, preflight, pressure, swap, usage
from reasoning_floor_time.reasoning_floor_time_guard import HOME, run_stage, stop_reason


def main(stage):
    if stage not in ("fit", "score") or sys.platform != "darwin" or ROOT != Path.cwd():
        raise SystemExit("Use fit or score on the local Mac")
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    os.environ.update(environment() | {"CUDA_VISIBLE_DEVICES": ""})
    with (HOME / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used, before = preflight(6.5, 930)
        time.sleep(5)
        low, start = preflight(6.5, 930)
        if before["swapouts"] != start["swapouts"] or low > used:
            raise SystemExit("Swap changed in preflight")
        then = time.monotonic()
        next_read = then + 0.5
        report = {
            "stage": stage,
            "launch": start,
            "free_gib": start["available_gib"],
            "peak_mib": 0,
            "pressure": 0,
            "swap_growth": 0,
            "free_mib": start["free_mib"],
            "ok": False,
        }

        def check(*_):
            nonlocal low, next_read
            used, free = swap()
            low = min(low, used)
            t = time.monotonic()
            if t > next_read:
                next_read = t + 0.5
                _, vm = preflight(0, 0)
                report["free_gib"] = min(report["free_gib"], vm["available_gib"])
            stats = usage(os.getpid())
            high = max(
                stats.resident_bytes,
                stats.physical_bytes,
                stats.peak_physical_bytes,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            report["peak_mib"] = max(report["peak_mib"], high / 2**20)
            report["pressure"] = max(report["pressure"], pressure())
            report["swap_growth"] = max(report["swap_growth"], used - low)
            report["free_mib"] = min(report["free_mib"], free)
            reason = stop_reason(
                report["swap_growth"],
                report["peak_mib"],
                report["free_gib"],
                free,
                report["pressure"],
                6.1,
                930,
            )
            if reason or t - then > 65:
                raise SystemExit(reason or "Timeout")

        try:
            signal.signal(signal.SIGALRM, check)
            signal.setitimer(signal.ITIMER_REAL, 0.025, 0.025)
            check()
            from .reasoning_floor_time_transfer import fit, score

            run_stage("test")
            (fit if stage == "fit" else score)()
            check()
            report["ok"] = True
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            report["wall_s"] = round(time.monotonic() - then, 4)
            report["utc"] = datetime.now(UTC).isoformat(timespec="seconds")
            with (HOME / "checks.jsonl").open("a") as log:
                print(json.dumps(report), file=log)
            print(report, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
