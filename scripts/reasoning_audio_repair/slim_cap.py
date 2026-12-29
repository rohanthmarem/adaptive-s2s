from __future__ import annotations

import math
import re
import subprocess
import sys
import time

from . import slim_pilot_stage as prior
from . import stages
from .common import ROOT, Rejected, now, require


CHECK, PILOT = prior.CHECK, prior.PILOT
BOUNDS = {CHECK: prior.BOUNDS[CHECK], PILOT: (4096, 11.5, 7, 300)}
ROUTE = "local_offline_apple_decoder"
STATUS = ("colab-pool", "status")
SYNTHETIC = ("test_pilot", "test_dispatch", "test_slim_pilot", "test_slim_cap")
TESTS = prior.TESTS + 14


def limits(stage):
    cap, launch, live, seconds = BOUNDS[stage]
    return {"combined_mib": cap, "minimum_gib": {"launch": launch, "live": live},
            "worker_seconds": seconds, "max_pressure": 1, "new_swapouts": 0,
            "swap_growth_mib": 0, "preflight_seconds": 5, "attempts": 1}


def host_ready(host):
    floor = limits(PILOT)["minimum_gib"]["launch"]
    require(host["pressure"] == 1, "pressure")
    require(math.isfinite(host["minimum_gib"]) and host["minimum_gib"] >= floor, "available")
    require(host["new_swapouts"] == host["growth_mib"] == 0
            and math.isfinite(host["swap_change_mib"]) and host["swap_change_mib"] <= 0, "swap")
    require(host["controllers"] == 0 and host["controller_rss_kib"] == {}, "controller")


def status_ready(status, design, receipt, window):
    require(status["checked"] is True and status["ready"] is True and status["exit_code"] == 0
            and status["allocation"] is False and status["accounts"] == ["FREE", "FREE"]
            and status["route"] == ROUTE and "stop" not in status
            and status["design"] == design and status["limits"] == limits(PILOT)
            and status["window"] == window and status["fixture_receipt"] == receipt, "status_gate")
    host_ready(status["host"])


def admission(record, current=None):
    stage = record["stage"]
    require(record["window"] == record["authorized_window"] and record["limits"] == limits(stage)
            and record["controllers"] == [] and record["metal"] is (stage == PILOT)
            and record["generation"] is (stage == PILOT), "pilot_limits")
    start, stop = map(prior.utc, record["window"])
    registered = prior.utc(record["registered_utc"])
    if current is not None:
        require(start <= current <= stop - prior.REMAINING[stage] and registered <= current, "pilot_window")
    if stage == CHECK:
        require({"status", "status_window_utc", "previous"}.isdisjoint(record), "fixture_scope")
        return
    status = record["status"]
    before, after = map(prior.utc, record["status_window_utc"])
    require(start <= before and before + 5 <= after == prior.utc(status["observed_utc"])
            and after <= registered <= after + 30 and (current is None or 0 <= current - after <= 30),
            "status_clock")
    status_ready(status, record["design"], record["previous"]["receipt"], record["window"])


def sample(host, memory, pressure, swap, initial_outs, low):
    host["minimum_gib"] = min(memory.available(), host["minimum_gib"])
    host["pressure"] = pressure()
    used = swap()[0]
    low = min(used, low)
    host["new_swapouts"] = memory.stats.remaining[3] - initial_outs
    host["swap_change_mib"] = used - host["swap_used_mib"]
    host["growth_mib"] = max(used - low, host["growth_mib"])
    host["samples"] += 1
    host_ready(host)
    return low


def preflight(report, memory, pressure, swap):
    host = {"pressure": pressure(), "minimum_gib": memory.available(), "swap_used_mib": swap()[0],
            "new_swapouts": 0, "swap_change_mib": 0, "growth_mib": 0, "samples": 0,
            "controllers": 0, "controller_rss_kib": {}}
    report["host"] = host
    host_ready(host)
    initial_outs = memory.stats.remaining[3]
    low = host["swap_used_mib"]

    def collect():
        nonlocal low
        low = sample(host, memory, pressure, swap, initial_outs, low)

    def controls():
        collect()
        rss = stages.inspect_bounded([])
        host.update(controllers=len(rss), controller_rss_kib=rss)
        collect()

    start = time.monotonic()
    while time.monotonic() - start < limits(PILOT)["preflight_seconds"]:
        collect()
        time.sleep(0.1)
    controls()
    report["checked"] = True
    response = subprocess.run(list(STATUS), stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=15, check=False, text=True)
    report["exit_code"] = response.returncode
    report["accounts"] = re.findall(r"\b(?:FREE|BUSY|UNAUTHENTICATED|UNREACHABLE|UNKNOWN|ERROR)\b",
                                    response.stdout)
    report["high_swap_guidance"] = "high" in response.stdout.lower() and "swap" in response.stdout.lower()
    require(response.returncode == 0 and report["accounts"] == ["FREE", "FREE"], "pool_status")
    controls()


def status(design, receipt, window):
    start, stop = map(prior.utc, window)
    require(start <= time.time() <= stop - prior.REMAINING[PILOT], "status_window")
    before = now()
    report = {"ready": False, "checked": False, "allocation": False, "exit_code": -1,
              "design": design, "route": ROUTE, "limits": limits(PILOT),
              "fixture_receipt": receipt, "window": window}
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        from guard_spoken_reasoning import pressure
        from synthesis_focus_guard import swap
        from synthesis_focus_slot import MacMemory

        preflight(report, MacMemory(), pressure, swap)
        require(time.time() <= stop - prior.REMAINING[PILOT], "status_window")
        report["ready"] = True
        status_ready(report, design, receipt, window)
    except Exception as exc:
        report["ready"] = False
        report["stop"] = str(exc) if isinstance(exc, Rejected) else type(exc).__name__
    report["observed_utc"] = now()
    return {"status": report, "status_window_utc": [before, report["observed_utc"]]}
