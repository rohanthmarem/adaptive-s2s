from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Event

from .. import source

ROOT = source.ROOT / "secondary"
PLAN = ROOT / "protocol.json"
SPEC = source.read(PLAN)
GUARD = SPEC["guard"]
MIB = 2**20


def slot(start, end):
    if (
        start.tzinfo != UTC or end.tzinfo != UTC
        or start < datetime.fromisoformat(GUARD["earliest"])
        or not timedelta() < end - start <= timedelta(seconds=GUARD["maximum_slot_s"])
    ):
        raise ValueError("Expected separately authorized secondary UTC slot")


def required_time(worker_budgets):
    duration = math.fsum(worker_budgets) + GUARD["reserve_s_after_workers"]
    if not math.isclose(duration, GUARD["minimum_remaining_s_before_first_worker"], abs_tol=1e-9, rel_tol=0):
        raise ValueError("Changed secondary study duration")
    return GUARD["minimum_remaining_s_before_first_worker"]


def watched(action, sample):
    finished = Event()

    def monitor():
        while not finished.wait(GUARD["poll_s"]):
            sample()

    sample()
    with ThreadPoolExecutor(max_workers=1) as pool:
        watch = pool.submit(monitor)
        try:
            result = action()
        finally:
            finished.set()
            watch.result()
    sample()
    return result


def live_limits(original):
    for key in (
        "launch_file_backed_gib", "running_file_backed_gib", "stable_s", "swap_free_mib",
        "preflight_growth_mib", "new_swapouts", "max_mib", "cutoff_margin_mib", "pressure",
        "nice", "requires_separate_slot_authorization",
    ):
        if original[key] != GUARD[key]:
            raise ValueError("Changed original guard " + key)
    if (
        original["available_gib"] != GUARD["preflight_available_gib"]
        or original["available_gib"] != GUARD["each_worker_launch_available_gib"]
        or original["swap_growth_mib"] != 8
    ):
        raise ValueError("Unexpected original preflight or swap budget")
    return original | {
        "available_gib": GUARD["live_available_gib"], "swap_growth_mib": GUARD["swap_growth_mib"],
        "earliest": GUARD["earliest"],
    }


def violation(record, *, preflight=False):
    if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in record.values()):
        return "invalid_measurement"
    if record["pressure"] != GUARD["pressure"]:
        return "pressure"
    if record["samples"] <= 0 or record["stable_s"] < GUARD["stable_s"]:
        return "stability"
    if record["swapouts"] - record["initial_swapouts"] != GUARD["new_swapouts"]:
        return "swapouts"
    if record["growth_mib"] > GUARD["preflight_growth_mib" if preflight else "swap_growth_mib"]:
        return "swap_growth"
    if record["min_free_mib"] < GUARD["swap_free_mib"]:
        return "free_swap"
    if record["available_gib"] < GUARD["preflight_available_gib" if preflight else "live_available_gib"]:
        return "headroom"
    if record["min_file_backed_gib"] < GUARD["launch_file_backed_gib" if preflight else "running_file_backed_gib"]:
        return "file_backed"
    if record["launch_file_backed_gib"] < GUARD["launch_file_backed_gib"]:
        return "launch_file_backed"
    if not preflight and record["launch_available_gib"] < GUARD["each_worker_launch_available_gib"]:
        return "launch_headroom"
    return None


def check(record, *, preflight=False):
    if reason := violation(record, preflight=preflight):
        raise ValueError("Invalid secondary guard record " + reason)


class LiveGuard:
    def __init__(self, preflight, counters):
        self.origin = preflight
        self.end = preflight.end
        self.counters = counters
        self.low = preflight.low
        self.values = preflight.record().copy()
        check(self.values, preflight=True)
        self.launch_count = 0
        self.stopped = None

    @property
    def remaining(self):
        return self.origin.remaining

    def observe(self, peak=0, *, launch=False):
        if self.stopped:
            return self.stopped
        if not self.launch_count and not launch:
            raise RuntimeError("Expected a launch observation")
        if launch and self.launch_count >= SPEC["comparison"]["fresh_worker_processes"]:
            raise RuntimeError("Too many worker launches")
        slot = self.origin.slot
        sample = slot.sample()
        backed, outs = self.counters(slot.memory.stats)
        if not all(math.isfinite(n) and n >= 0 for n in (
            sample.used, sample.free, sample.available, backed, outs, peak, self.low,
        )):
            self.stopped = "invalid_measurement"
            return self.stopped
        self.low = min(self.low, sample.used)
        r = self.values
        r["samples"] += 1
        r["pressure"] = sample.pressure
        r["available_gib"] = min(r["available_gib"], sample.available)
        r["min_free_mib"] = min(r["min_free_mib"], sample.free)
        r["growth_mib"] = max(r["growth_mib"], sample.used - self.low)
        r["min_file_backed_gib"] = min(r["min_file_backed_gib"], backed)
        r["swapouts"] = outs
        if launch:
            self.launch_count += 1
            r["launch_number"] = self.launch_count
            r["launch_available_gib"] = sample.available
            r["launch_file_backed_gib"] = backed
            r["launch_sample"] = r["samples"]
        self.stopped = violation(r)
        if self.stopped is None and peak >= (GUARD["max_mib"] - GUARD["cutoff_margin_mib"]) * MIB:
            self.stopped = "memory_cap"
        if self.stopped is None and self.remaining < GUARD["deadline_margin_s"]:
            self.stopped = "deadline"
        return self.stopped

    def require(self):
        if reason := self.observe(launch=True):
            raise SystemExit("Launch blocked " + reason)

    def checkpoint(self, peak=0):
        if reason := self.observe(peak):
            raise SystemExit("Secondary guard stopped " + reason)

    def record(self):
        return self.values.copy()


def check_final(prior, current):
    check(current)
    if (
        current["samples"] <= prior["samples"]
        or any(current[k] != prior[k] for k in (
            "launch_number", "launch_sample", "launch_available_gib", "launch_file_backed_gib",
            "initial_swapouts", "stable_s",
        ))
        or any(current[k] > prior[k] for k in ("available_gib", "min_free_mib", "min_file_backed_gib"))
    ):
        raise ValueError("Changed final resource record")


def check_sequence(prior, current, index):
    check(current)
    if (
        current["initial_swapouts"] != prior["initial_swapouts"]
        or current["launch_number"] != index
        or not prior["samples"] < current["launch_sample"] < current["samples"]
        or current["stable_s"] != prior["stable_s"]
        or any(current[key] > prior[key] for key in ("available_gib", "min_free_mib", "min_file_backed_gib"))
        or current["available_gib"] > current["launch_available_gib"]
        or current["min_file_backed_gib"] > current["launch_file_backed_gib"]
    ):
        raise ValueError("Changed secondary launch order or cumulative resource counters")
