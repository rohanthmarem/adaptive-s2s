from __future__ import annotations

import hashlib
import math
from pathlib import Path

from scripts import decode_d18b_shutdown as shutdown
from scripts.decode_d18_launch import locked, parse
from scripts.decode_d18_pilot_guard import Budget, Refused, controllers, require
from scripts.decode_d18_shadow_admission import processes

PROFILE = "D18b-reserve32"
CONTROLLERS = Path("experiments/decode/d18/pilot.controllers.json")
SOURCE = "4abdc41932543b9db9190118488274f5f9aff4916955e960492df88db912843e"
RESERVE_MIB = 32
ORIGINAL_MAX_KIB = 100 * 1024 - 1
SERVICE_MAX_KIB = 128 * 1024 - 1
FLOORS = {
    "free_inactive_gib": [9.9 + RESERVE_MIB / 1024, 8.9 + RESERVE_MIB / 1024],
    "file_backed_gib": [5.3 + RESERVE_MIB / 1024, 4.0 + RESERVE_MIB / 1024],
    "free_swap_mib": 800 + RESERVE_MIB,
}


def original():
    return parse(locked(CONTROLLERS, SOURCE))


def contract(base_mib):
    require(type(base_mib) is int and base_mib in (400, 512, 3072), "original_cap")
    return dict(profile=PROFILE, source=SOURCE, original_mib=base_mib, combined_mib=base_mib - RESERVE_MIB,
                original_max_kib=ORIGINAL_MAX_KIB, service_max_kib=SERVICE_MAX_KIB, floors=FLOORS)


def adjust(spec):
    require(spec == original() and spec["archive"]["max_rss_kib"] == ORIGINAL_MAX_KIB, "controller_pin")
    require(0 < SERVICE_MAX_KIB - ORIGINAL_MAX_KIB < RESERVE_MIB * 1024, "reserve")
    return spec | {"archive": spec["archive"] | {"max_rss_kib": SERVICE_MAX_KIB}}


def identity_sample(link, rows):
    pid = link["pid"]
    if pid not in rows:
        return {"present": False}
    parent, group, state, cpu, rss, command = rows[pid]
    raw = command.encode()
    matched = (parent, group, len(raw), hashlib.sha256(raw).hexdigest()) == (
        link["ppid"], link["pgid"], link["bytes"], link["sha256"]
    )
    if not matched:
        return {"present": True, "verified": False}
    return {"present": True, "verified": True, "pid": pid, "rss_kib": rss,
            "cpu_percent": cpu if math.isfinite(cpu) else None, "state": state}


def admit(spec, rows, journal):
    effective = adjust(spec)
    sample = identity_sample(effective["archive"], rows)
    sample["admitted"] = False
    journal["service_checks"] = [*journal.get("service_checks", ()), sample]
    try:
        found = controllers(effective, rows)
        require(not any(link["pid"] in found for link in effective["chain"]), "remote_present")
    except Refused as error:
        sample["reason"] = str(error)
        if sample["reason"] == "controller_rss":
            violations = []
            for link in [*effective["chain"], effective["archive"]]:
                seen = identity_sample(link, rows)
                if seen.get("verified") and not 0 < seen["rss_kib"] <= link["max_rss_kib"]:
                    violations.append({**seen, "max_rss_kib": link["max_rss_kib"]})
            sample["out_of_range"] = violations
        raise
    sample["admitted"] = True
    journal["archiver"] = effective["archive"]["pid"] in found


class ReserveBudget(Budget):
    def __init__(self, base_mib):
        limits = contract(base_mib)
        super().__init__(base_mib)
        self.cap_mib = limits["combined_mib"]
        self.report["reserve"] = limits

    def observe(self, sample, *, active):
        super().observe(sample, active=active)
        self.failed = True
        index = int(active)
        require(sample.free_inactive_gib >= FLOORS["free_inactive_gib"][index], "reserve_free")
        require(sample.file_backed_gib >= FLOORS["file_backed_gib"][index], "reserve_backed")
        require(sample.free_swap_mib >= FLOORS["free_swap_mib"], "reserve_swap")
        self.failed = False


class Supervisor(shutdown.Supervisor):
    def __init__(self, deadline, cap_mib, spec):
        super().__init__(deadline, cap_mib, spec)
        self.budget = ReserveBudget(cap_mib)
        self.guard.update(self.budget.report)
        self.budget.report = self.guard

    def admission(self):
        admit(self.spec, processes(), self.guard)


def verify(guard, base_mib, *, launches):
    limits = contract(base_mib)
    first = guard["preflight"]
    require(type(launches) is int and launches in (0, 1, 4), "expected_launches")
    for index, row in enumerate((first, guard)):
        require(row["reserve"] == limits and row["pressure"] == 1 and row["growth_mib"] == 0
                and row["initial_swapouts"] == row["swapouts"] == first["initial_swapouts"], "reserve_receipt")
        require(0 < row["peak_bytes"] < limits["combined_mib"] * 2**20
                and row["min_free_swap_mib"] >= FLOORS["free_swap_mib"]
                and row["min_free_inactive_gib"] >= FLOORS["free_inactive_gib"][index]
                and row["min_file_backed_gib"] >= FLOORS["file_backed_gib"][index], "reserve_floors")
        require(row["launches"] == index * launches and row["stable_s"] == first["stable_s"] >= 10
                and row["samples"] > 0 and row["max_interval_s"] > 0, "reserve_observation")
        checks = row["service_checks"]
        require(len(checks) >= 1 + index * max(1, launches)
                and row["archiver"] is checks[-1]["present"], "admission_count")
        for entry in checks:
            require(entry["admitted"] is True and "reason" not in entry, "admission")
            if entry["present"] is not False:
                require(entry["present"] is entry["verified"] is True and entry["pid"] == 1310
                        and entry["cpu_percent"] == 0 and entry["state"] == "Ss"
                        and 0 < entry["rss_kib"] <= SERVICE_MAX_KIB, "archive_receipt")
    require(guard["samples"] > first["samples"] and guard["peak_bytes"] >= first["peak_bytes"]
            and guard["service_checks"][:len(first["service_checks"])] == first["service_checks"]
            and all(guard[key] <= first[key] for key in
                    ("min_free_inactive_gib", "min_file_backed_gib", "min_free_swap_mib")), "reserve_progress")
    require(len(guard.get("departures", [])) == launches, "departure_count")
    for event in guard.get("departures", []):
        require(event["empty"] == 2 and event["polls"] >= 2 and event["root"] > 1
                and 0 <= event["elapsed_ms"] < 200, "departure")
