from __future__ import annotations

import math
import os
import resource
import signal
import sys
from dataclasses import astuple
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_pilot as pilot
from scripts import decode_d18b as continuation
from scripts.decode_d18_launch import interrupt
from scripts.decode_d18_pilot_guard import Budget, require

ENTRY = Path("scripts/decode_d18b_synthetic.py")
ROOT = Path("experiments/decode/d18b/synthetic_isolated")
SLOT = ROOT / "pilot.synthetic.slot.json"
PLAN_SHA = "71b01064c8e8d89ac6c7a255dabcba9eb5e2ecab26e30d57a94c876e5ed8b14a"
FLOORS = {"free_inactive_gib": [7.45, 6.5], "file_backed_gib": [4.0, 3.5]}


class SyntheticBudget(Budget):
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
        require(sample.free_inactive_gib >= (6.5 if active else 7.45), "free_inactive")
        require(sample.file_backed_gib >= (3.5 if active else 4.0), "file_backed")
        self.failed = False


class SyntheticSupervisor(continuation.Supervisor):
    def __init__(self, deadline, cap_mib, spec):
        require(cap_mib == 512, "synthetic_cap")
        super().__init__(deadline, cap_mib, spec)
        self.budget = SyntheticBudget(cap_mib)
        self.budget.report = self.guard
        self.guard["synthetic_floors"] = FLOORS


def output(stage, name):
    require(stage == "synthetic" and name in ("attempt", "result"), "stage")
    return ROOT / f"pilot.synthetic.{name}.json"


def registered(record):
    require(record["stage"] == "synthetic" and record["prior_sha256"] is None
            and record["grant_sha256"] is None, "synthetic_only")
    bundle = continuation.registered(record)
    slot = bundle[0]
    require(slot["continuation_sha256"] == PLAN_SHA and slot["synthetic_floors"] == FLOORS
            and slot["stage"] == "synthetic" and slot["pilot_authorized"] is False
            and slot["attempts"] == 1 and slot["retries"] == 0
            and slot["required_checks"] == sum(slot["suites"].values()) == 95
            and str(ENTRY) in slot["synthetic_files"], "synthetic_slot")
    pilot.verify(slot["synthetic_files"])
    return bundle


def main():
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(__file__).absolute() == ENTRY.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)
    option, *args = sys.argv[1:]
    require((option == "--worker" and len(args) == 5 and args[0] == "synthetic" and args[2] == "0")
            or (option == "--go-synthetic" and len(args) == 2), "synthetic_only")
    pilot.LAUNCHER = ENTRY
    pilot.REGISTRATION = SLOT
    pilot.registered = registered
    pilot.path = output
    pilot.Supervisor = SyntheticSupervisor
    if option == "--worker":
        pilot.checks = continuation.observed(pilot.checks)
        return pilot.child(*args)
    return pilot.run("synthetic", *args)


if __name__ == "__main__":
    raise SystemExit(main())
