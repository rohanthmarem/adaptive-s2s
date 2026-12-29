from __future__ import annotations

import math
from dataclasses import astuple

from scripts import decode_d18b_reserve as reserve
from scripts.decode_d18_pilot_guard import require

LIMITS = {
    "free_inactive_gib": [9.5, 7.5],
    "file_backed_gib": [5.0, 4.03125],
    "combined_mib_exclusive": [192, 2560],
    "free_swap_mib": 832,
    "pressure": 1,
    "stable_s": 10,
    "period_ms": 40,
    "growth_mib": 0,
    "new_swapouts": 0,
}


def floors(free, backed, rss, active):
    index = int(active)
    require(0 < rss < LIMITS["combined_mib_exclusive"][index] * 2**20, "rss")
    require(free >= LIMITS["free_inactive_gib"][index], "free_inactive")
    require(backed >= LIMITS["file_backed_gib"][index], "file_backed")


class Budget:
    def __init__(self, phase, previous=None):
        require(phase in ("setup", "stock", "tap") and (previous is None) == (phase == "setup"), "phase")
        self.failed = False
        self.report = dict(phase=phase, limits=LIMITS, samples=0, peak_bytes=0, growth_mib=0)
        if previous is not None:
            verify(previous, "setup" if phase == "stock" else "stock")
            self.report.update(initial_swapouts=previous["initial_swapouts"],
                               low_used_mib=previous["low_used_mib"])

    def observe(self, sample, *, active):
        require(not self.failed, "previous_failure")
        self.failed = True
        require(all(math.isfinite(value) and value >= 0 for value in astuple(sample)), "counter")
        row = self.report
        require(not active or row["phase"] != "setup", "setup_active")
        row["samples"] += 1
        row["pressure"] = sample.pressure
        row["peak_bytes"] = max(row["peak_bytes"], sample.rss_bytes)
        row.setdefault("initial_swapouts", sample.swapouts)
        row["swapouts"] = sample.swapouts
        row["low_used_mib"] = min(row.get("low_used_mib", sample.swap_used_mib), sample.swap_used_mib)
        row["growth_mib"] = max(row["growth_mib"], sample.swap_used_mib - row["low_used_mib"])
        for key in ("free_inactive_gib", "file_backed_gib", "free_swap_mib"):
            value = getattr(sample, key)
            row["min_" + key] = min(row.get("min_" + key, value), value)
        if not active:
            row["last_admission"] = [sample.free_inactive_gib, sample.file_backed_gib, sample.rss_bytes]
        require(sample.pressure == 1, "pressure")
        require(sample.free_swap_mib >= LIMITS["free_swap_mib"], "free_swap")
        require(row["growth_mib"] == 0 and row["initial_swapouts"] == sample.swapouts, "swap")
        floors(sample.free_inactive_gib, sample.file_backed_gib, sample.rss_bytes, active)
        self.failed = False


class Supervisor(reserve.Supervisor):
    def __init__(self, deadline, phase, previous=None):
        super().__init__(deadline, 3072, reserve.original())
        self.budget = Budget(phase, previous)
        self.guard = self.budget.report
        self.guard.update(max_interval_s=0, launches=0, threads=0, processes=0)

    def launch(self, args, receive):
        require(self.guard["phase"] != "setup" and self.guard["launches"] == 0
                and "preflight" in self.guard, "launch")
        return super().launch(args, receive)


def verify(guard, phase):
    require(phase in ("setup", "stock", "tap"), "phase")
    active = phase != "setup"
    first = guard["preflight"]
    for row in (first, guard):
        require(row["phase"] == phase and row["limits"] == LIMITS and row["pressure"] == 1
                and row["growth_mib"] == 0 and row["swapouts"] == row["initial_swapouts"] == first["swapouts"]
                and 0 <= row["low_used_mib"] <= first["low_used_mib"]
                and row["min_free_swap_mib"] >= LIMITS["free_swap_mib"], "resource_receipt")
        require(row["stable_s"] == first["stable_s"] >= 10 and row["samples"] > 0
                and row["max_interval_s"] > 0 and row["service_checks"]
                and all(c["admitted"] is True and "reason" not in c for c in row["service_checks"]), "admission")
        require(row["archiver"] is row["service_checks"][-1]["present"], "archiver")
        for check in row["service_checks"]:
            require(check["present"] is False or (check["present"] is check["verified"] is True
                    and check["pid"] == 1310 and check["cpu_percent"] == 0 and check["state"] == "Ss"
                    and 0 < check["rss_kib"] <= reserve.SERVICE_MAX_KIB), "archive_receipt")
        floors(*row["last_admission"], False)
        floors(row["min_free_inactive_gib"], row["min_file_backed_gib"], row["peak_bytes"], active and row is guard)
    require(first["launches"] == 0 and guard["launches"] == int(active)
            and len(guard.get("departures", [])) == int(active) and guard["samples"] > first["samples"]
            and guard["peak_bytes"] >= first["peak_bytes"] and len(guard["service_checks"]) >= 2 + int(active)
            and guard["service_checks"][:len(first["service_checks"])] == first["service_checks"]
            and all(guard[k] <= first[k] for k in
                    ("min_free_swap_mib", "min_file_backed_gib", "min_free_inactive_gib")),
            "phase_totals")
    for departure in guard.get("departures", []):
        require(departure["root"] > 1 and departure["empty"] == 2 and departure["polls"] >= 2
                and 0 <= departure["elapsed_ms"] < 200, "departure")
