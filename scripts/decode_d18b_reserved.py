from __future__ import annotations

import os
import re
import resource
import signal
import sys
from datetime import datetime
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_pilot as pilot
from scripts import decode_d18b_bound as bound
from scripts import decode_d18b_reserve as reserve
from scripts import decode_d19_veto as checks
from scripts.decode_d18_launch import interrupt
from scripts.decode_d18_pilot_guard import require

ROOT = Path("experiments/decode/d18b/reserve")
ENTRY = Path("scripts/decode_d18b_reserved.py")
PROFILE_SHA = "cb61d16618219faab4c7bdcd79c9c4455d4c6697163c2c043d416aef38f68023"
BINDING_SHA = "06cc9c7d3a539740e41a7a6bedfaea7ac4883fdcc46f776cece8fcfb47557748"
REFUSAL_SHA = "8a44a30d37fe969f711ddfe1b9d09c35f6954a1ea28628fe672b390c1dfeafff"


def output(stage, name):
    require(stage in pilot.WALL and name in ("attempt", "result"), "path")
    return (ROOT if stage == "measurement" else pilot.ROOT) / f"pilot.{stage}.{name}.json"


def proof(pins, before):
    require(set(pins) == {"slot", "attempt", "result"}, "reserve_pins")
    slot, attempt, result = (checks.read(checks.path("checks", key), pins[key])
                             for key in ("slot", "attempt", "result"))
    checks.completed("checks", slot, attempt, result, pins, before)
    plan = checks.read(checks.PLAN, slot["registration_sha256"])
    require(result["data"] == checks.counts(sum(checks.SUITES.values()))
            and plan["files"][str(ROOT / "proposal.json")] == PROFILE_SHA, "reserve_checks")
    checks.verify_plan(plan)


def design(schedule):
    require(schedule["entry"] == str(ENTRY) and schedule["profile_sha256"] == PROFILE_SHA
            and schedule["prior_refusal_sha256"] == REFUSAL_SHA and schedule["binding_sha256"] == BINDING_SHA
            and schedule["explicit_go"] is schedule["cpu_only"] is schedule["controllers_absent"] is True
            and schedule["promotion"] is False
            and all(type(schedule[k]) is int and schedule[k] == v for k, v in (
                ("attempts", 1), ("retries", 0), ("prior_pairs_reused", 0), ("worker_limit_seconds", 480)
            ))
            and schedule["reserve_setup"] == reserve.contract(400)
            and schedule["reserve_measurement"] == reserve.contract(3072), "reserve_schedule")
    require(all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", schedule[k])
                for k in ("setup", "measurement_latest", "host_reserved_until")), "reserve_utc")
    setup = datetime.fromisoformat(schedule["setup"])
    latest = datetime.fromisoformat(schedule["measurement_latest"])
    end = datetime.fromisoformat(schedule["host_reserved_until"])
    require(setup < latest and (end - latest).total_seconds() >= 480, "reserve_window")
    return setup, latest


def scheduled(schedule):
    setup, latest = design(schedule)
    plan = checks.read(ROOT / "proposal.json", PROFILE_SHA)
    pilot.verify(plan["source"])
    proof(schedule["reserve_checks"], setup)
    return setup, latest


class Status:
    def __init__(self, supervisor):
        self.owner = supervisor
        self.tree = {"samples": 0, "peak_bytes": 0, "processes": 0, "threads": 0}

    def sample(self, worker=None, *, peak=0):
        if worker is not None:
            rss, threads, count = reserve.shutdown.baseline.group_memory(worker, self.owner.kernel)
            peak = max(peak, rss)
            self.tree["processes"] = max(self.tree["processes"], count)
            self.tree["threads"] = max(self.tree["threads"], threads)
        self.tree["samples"] += 1
        self.tree["peak_bytes"] = max(self.tree["peak_bytes"], peak)
        self.owner.sample(peak=peak)

    def admission(self):
        self.owner.admission()


def check_status(supervisor, record):
    require(supervisor.guard["launches"] == 0 and "preflight" in supervisor.guard
            and "status_tree" not in record and supervisor.guard["reserve"] == reserve.contract(400),
            "setup_phase")
    status = Status(supervisor)
    record["status_tree"] = status.tree
    checks.pool(status, record)
    supervisor.sample()
    reserve.verify(supervisor.guard, 400, launches=0)


def verify_status(grant):
    tree = grant["status_tree"]
    departure = grant["status_departure"]
    require(grant["availability"] == {"mac": "FREE", "vm": "FREE"} and grant["status_exit"] == 0
            and 0 < grant["status_wall_s"] <= 18 and grant["status_cpu_s"] >= 0
            and tree["samples"] >= 3 and tree["processes"] > 0 and tree["threads"] > 0
            and 0 < tree["peak_bytes"] <= grant["setup_guard"]["peak_bytes"]
            and departure["prior"] == departure["late"] == []
            and departure["empty"] == departure["polls"] == 2 and 0 <= departure["elapsed_ms"] < 200,
            "setup_status")


def bind(schedule, grant, start):
    setup, latest = scheduled(schedule)
    require(all(schedule[key] == grant[key] for key in (
        "entry", "profile_sha256", "prior_refusal_sha256", "binding_sha256", "reserve_setup",
        "reserve_measurement", "reserve_checks", "cpu_only", "controllers_absent", "explicit_go",
        "promotion", "attempts", "retries", "prior_pairs_reused"
    )), "reserve_grant")
    release = datetime.fromisoformat(grant["release"])
    end = datetime.fromisoformat(grant["deadline"])
    require(setup <= datetime.fromisoformat(grant["setup_checked_at"])
            <= datetime.fromisoformat(grant["status_checked_at"]) <= release <= latest
            and release <= start < end <= datetime.fromisoformat(schedule["host_reserved_until"])
            and (end - release).total_seconds() == 480, "reserve_order")
    verify_status(grant)
    reserve.verify(grant["setup_guard"], 400, launches=0)


def registered(record):
    require(record["stage"] == "measurement", "reserved_measurement")
    bundle = bound.registered(record)
    grant = bundle[-1]
    schedule = checks.read(ROOT / "pilot.setup.schedule.json", grant["reserve_schedule_sha256"])
    bind(schedule, grant, datetime.fromisoformat(record["start"]))
    return bundle


class Replay(pilot.Study):
    def run(self, supervisor, stage):
        data = super().run(supervisor, stage)
        reserve.verify(supervisor.guard, 3072, launches=4)
        return data


def main():
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(__file__).absolute() == ENTRY.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)
    option, *args = sys.argv[1:]
    worker = option == "--worker"
    require((worker and len(args) == 5 and args[0] == "measurement" and args[2] in ("0", "1", "2", "3"))
            or (option == "--go-measurement" and len(args) == 4), "stage")
    pilot.LAUNCHER = ENTRY
    pilot.REGISTRATION = bound.bridge.continuation.ORIGINAL
    pilot.GRANT = ROOT / "pilot.measurement.slot.json"
    pilot.Supervisor = reserve.Supervisor
    pilot.Study = Replay
    pilot.registered = registered
    pilot.path = output
    if worker:
        pilot.exclude_training_frontend = bound.bridge.continuation.frontend
        pilot.verify_runtime = bound.bridge.continuation.runtime
        return pilot.child(*args)
    return pilot.run("measurement", *args)


if __name__ == "__main__":
    raise SystemExit(main())
