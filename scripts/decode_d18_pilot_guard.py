from __future__ import annotations

import hashlib
import math
from dataclasses import astuple, dataclass

from scripts.decode_d18_shadow_admission import worker


class Refused(RuntimeError):
    pass


def require(condition, code):
    if not condition:
        raise Refused(code)


def controllers(spec, rows):
    remote = spec["chain"]
    archive = spec["archive"]
    pins = {link["pid"] for link in [*remote, archive]}
    groups = {link["pgid"] for link in [*remote, archive]}
    matched = {}
    for chain in (remote, [archive]):
        if not any(link["pid"] in rows for link in chain):
            continue
        for link in chain:
            pid = link["pid"]
            require(pid in rows, "partial_chain")
            parent, group, state, cpu, rss, command = rows[pid]
            arg = command.encode()
            identity = parent, group, len(arg), hashlib.sha256(arg).hexdigest()
            require(identity == (link["ppid"], link["pgid"], link["bytes"], link["sha256"]), "link")
            require(state and state[0] in spec["state_first_character"] and cpu == 0, "activity")
            require(link is not archive or state == archive["state"], "archive")
            require(0 < rss <= link["max_rss_kib"], "controller_rss")
            matched[pid] = rss
    for pid, (parent, group, state, _, _, command) in rows.items():
        if pid in pins:
            continue
        require(pid not in spec["retired_pids"] and group not in spec["retired_groups"], "retired")
        require(parent not in pins and group not in groups, "extra_member")
        require(not worker(command, state[0]), "other_job")
    return matched


@dataclass(frozen=True, slots=True)
class Sample:
    free_inactive_gib: float
    file_backed_gib: float
    free_swap_mib: float
    swap_used_mib: float
    swapouts: int
    pressure: int
    rss_bytes: int


class Budget:
    def __init__(self, cap_mib):
        require(cap_mib in (400, 512, 3072), "budget")
        self.cap_mib = cap_mib
        self.low = math.inf
        self.report = {"samples": 0, "peak_bytes": 0, "growth_mib": 0}
        self.failed = False

    def observe(self, sample, *, active):
        require(not self.failed, "previous_failure")
        self.failed = True
        require(all(math.isfinite(value) and value >= 0 for value in astuple(sample)), "counter")
        record = self.report
        self.low = min(self.low, sample.swap_used_mib)
        record["samples"] += 1
        record["pressure"] = sample.pressure
        record["peak_bytes"] = max(record["peak_bytes"], sample.rss_bytes)
        record["growth_mib"] = max(record["growth_mib"], sample.swap_used_mib - self.low)
        record.setdefault("initial_swapouts", sample.swapouts)
        record["swapouts"] = sample.swapouts
        for key in ("free_inactive_gib", "file_backed_gib", "free_swap_mib"):
            value = getattr(sample, key)
            record["min_" + key] = min(record.get("min_" + key, value), value)
        require(sample.pressure == 1, "pressure")
        require(0 < sample.rss_bytes < self.cap_mib * 2**20, "rss")
        require(sample.free_swap_mib >= 800, "free_swap")
        require(record["growth_mib"] == 0 and record["initial_swapouts"] == sample.swapouts, "swap")
        require(sample.free_inactive_gib >= (8.9 if active else 9.9), "free_inactive")
        require(sample.file_backed_gib >= (4 if active else 5.3), "file_backed")
        self.failed = False
