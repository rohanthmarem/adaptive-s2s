from __future__ import annotations

import math
import os
import resource
import signal
import sys
from datetime import datetime
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_pilot as pilot
from scripts import decode_d18b as continuation
from scripts import decode_d18b_synthetic as isolated
from scripts.decode_d18_launch import interrupt, locked, parse
from scripts.decode_d18_pilot_guard import require

ENTRY = Path("scripts/decode_d18b_bridge.py")
ROOT = continuation.ROOT / "bridge"
PLAN = ROOT / "registration.json"
ISOLATED = {
    "slot": "de7a6fac85bdb66a2ec200f5d0a080bf027e917a5063ceadbee4f2ce57f1b730",
    "attempt": "7ba49e358bbb310cf98ba0b27d1a71ba6a0bb0da2cd3d612089ca7a92dcaef67",
    "result": "735a77ba7b45a09147cb194a8528e2dcf51385514309147c830a7aa9a5c7d4d8",
}


def read(path, pin):
    return parse(locked(path, pin))


def documents(root, pins):
    return tuple(read(root / f"pilot.synthetic.{key}.json", pins[key]) for key in ("slot", "attempt", "result"))


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def counter(value, expected):
    return type(value) is int and value == expected


def resources(guard, *, setup=False):
    initial = guard["preflight"]
    floors = {"free_inactive_gib": [9.9, 8.9], "file_backed_gib": [5.3, 4]} if setup else isolated.FLOORS
    cap = 400 if setup else 512
    for index, row in enumerate((initial, guard)):
        launched = 0 if setup else index
        require("synthetic_floors" not in row if setup else row["synthetic_floors"] == floors, "floors")
        require(counter(row["pressure"], 1) and type(row["archiver"]) is bool
                and counter(row["launches"], launched) and counter(row["processes"], launched)
                and type(row["threads"]) is int and (row["threads"] >= 1 if launched else row["threads"] == 0)
                and type(row["samples"]) is int and row["samples"] > 0, "counts")
        for field in ("min_free_inactive_gib", "min_file_backed_gib", "min_free_swap_mib",
                      "stable_s", "max_interval_s", "growth_mib"):
            require(number(row[field]), "finite")
        require(row["min_free_inactive_gib"] >= floors["free_inactive_gib"][index]
                and row["min_file_backed_gib"] >= floors["file_backed_gib"][index]
                and type(row["peak_bytes"]) is int and 0 < row["peak_bytes"] < cap * 2**20
                and row["min_free_swap_mib"] >= 800 and row["growth_mib"] == 0
                and counter(row["swapouts"], initial["initial_swapouts"])
                and counter(row["initial_swapouts"], initial["initial_swapouts"]) and row["swapouts"] >= 0
                and row["stable_s"] >= 10 and row["max_interval_s"] > 0, "resources")
    require(guard["samples"] > initial["samples"] and guard["peak_bytes"] >= initial["peak_bytes"]
            and guard["max_interval_s"] >= initial["max_interval_s"] and guard["stable_s"] == initial["stable_s"]
            and all(guard[key] <= initial[key] for key in (
                "min_free_inactive_gib", "min_file_backed_gib", "min_free_swap_mib"
            )), "monotonic")


def evidence(slot, attempt, result, suites, pins, until):
    require(slot["id"] == "D18-CPU-WORKER" and slot["stage"] == "synthetic" and slot["pilot_authorized"] is False
            and slot["continuation_sha256"] == isolated.PLAN_SHA
            and all(slot[k] is True for k in ("explicit_go", "cpu_only", "synthetic_only",
                                             "controllers_absent", "stop_on_first_failure"))
            and counter(slot["attempts"], 1) and counter(slot["retries"], 0)
            and slot["synthetic_floors"] == isolated.FLOORS
            and slot["cap_mib"] == pilot.CAP and slot["wall_s"] == pilot.WALL, "scope")
    count = sum(suites.values())
    require(count > 0 and slot["suites"] == suites and counter(slot["required_checks"], count)
            and all(type(n) is int and n > 0 for n in slot["suites"].values()), "tests")
    require(set(attempt) == {"stage", "registration_sha256", "release", "start", "prior_sha256",
                             "grant_sha256", "supervisor"} and attempt["stage"] == "synthetic"
            and attempt["prior_sha256"] is attempt["grant_sha256"] is None
            and attempt["registration_sha256"] == pins["slot"] and result["attempt_sha256"] == pins["attempt"]
            and attempt["release"] == slot["starts"]["synthetic"]
            and all(result[k] == v for k, v in attempt.items()), "attempt")
    start, end = map(datetime.fromisoformat, (result["start"], result["end"]))
    deadline = pilot.slot(result["release"], "synthetic", start)
    require(datetime.fromisoformat(slot["deadline"]) == deadline and start < end <= until
            and end < deadline, "time")
    expected = {"tests": count, "skipped": 0, "errors": 0, "failures": 0, "catalog_opens": 0}
    require(result["passed"] is True and counter(result["exit"], 0) and result["step"] == "payload"
            and not ({"stop", "failure", "checks_failed"} & result.keys())
            and result["data"] == expected and all(type(n) is int for n in result["data"].values()), "checks")
    guard = result["guard"]
    resources(guard)
    require(len(result["operations"]) == len(guard["departures"]) == 1, "launch")
    duration = (end - start).total_seconds()
    operation = result["operations"][0]
    require(counter(operation["received"], 0) and all(
        number(operation[k]) and operation[k] > 0 for k in ("cpu_s", "wall_s", "supervisor_cpu_s")
    ) and operation["wall_s"] + guard["stable_s"] <= duration, "operation")
    departure = guard["departures"][0]
    require(type(result["supervisor"]) is int and result["supervisor"] > 1
            and type(departure["root"]) is int and departure["root"] > 1
            and result["supervisor"] != departure["root"] and departure["late"] == departure["prior"] == []
            and counter(departure["polls"], 2) and counter(departure["empty"], 2)
            and number(departure["elapsed_ms"]) and 0 <= departure["elapsed_ms"] < 200, "departure")


def verify_sources(plan, slot):
    extension = read(continuation.PLAN, isolated.PLAN_SHA)
    worker = read(continuation.ORIGINAL, extension["files"][str(continuation.ORIGINAL)])
    inputs = read(pilot.INPUTS, worker["files"][str(pilot.INPUTS)])
    study = read(pilot.DESIGN, inputs["prior_sha256"][str(pilot.DESIGN)])
    earlier = read(continuation.EARLIER, extension["files"][str(continuation.EARLIER)])
    continuation.synthetic_rules(slot, worker, extension)
    require(plan["guard"] == worker["guard"] == study["guard"] == extension["guard"]
            and plan["isolated"] == ISOLATED and plan["id"] == "D18b-receipt-bridge"
            and plan["entry"] == str(ENTRY) and plan["synthetic_floors"] == isolated.FLOORS
            and plan["cap_mib"] == pilot.CAP and plan["wall_s"] == pilot.WALL
            and plan["promotion"] is extension["promotion"] is False and extension["id"] == "D18b"
            and slot["entry"] == str(isolated.ENTRY) and slot["required_checks"] == 95
            and slot["previous_refusal_commit"] == "a53d115e" and slot["previous_launches"] == 0
            and plan["slot_commit"] == "06ac9477" and plan["result_commit"] == "cd210787", "lineage")
    pins = {}
    for group in (inputs["prior_sha256"], study["files"], inputs["source_snapshot"], worker["files"],
                  earlier["files"], extension["files"], slot["synthetic_files"]):
        require(all(pins.get(k, v) == v for k, v in group.items()), "conflicting_pin")
        pins.update(group)
    require(len(pins) == plan["inherited_pins"] == 144 and str(ENTRY) in plan["files"]
            and all(pins.get(k, v) == v for k, v in plan["files"].items()), "sources")
    tests = {path for path in pins if path.startswith("tests/")}
    tests.update(name.replace(".", "/") + ".py" for name in extension["suites"] | plan["suites"])
    require(tests <= plan["files"].keys() and set(plan["suites"]) == {"tests.test_decode_d18b_bridge"}
            and not (extension["suites"].keys() & plan["suites"].keys()), "test_pins")
    pilot.verify(pins | plan["files"])
    return extension


def links(slot, plan):
    require(slot["explicit_go"] is True and slot["continuation_sha256"] == isolated.PLAN_SHA
            and all(slot["synthetic_" + key + "_sha256"] == pin for key, pin in ISOLATED.items())
            and slot["guard"] == plan["guard"], "bridge")


def check_slot(slot, plan):
    links(slot, plan)
    worker = read(continuation.ORIGINAL, plan["files"][str(continuation.ORIGINAL)])
    require(slot["files"] == worker["files"], "test_sources")
    require(slot["stage"] == "synthetic" and slot["id"] == "D18-CPU-WORKER"
            and slot["suites"] == plan["suites"] and slot["entry"] == str(ENTRY)
            and slot["pilot_authorized"] is False and slot["synthetic_floors"] == isolated.FLOORS
            and slot["synthetic_only"] is True and slot["cpu_only"] is True
            and slot["controllers_absent"] is True and slot["stop_on_first_failure"] is True
            and counter(slot["attempts"], 1) and counter(slot["retries"], 0)
            and counter(slot["required_checks"], sum(plan["suites"].values())), "bridge_checks")


def bridge_proof(grant, plan, start):
    pins = {key: grant["bridge_" + key + "_sha256"] for key in ISOLATED}
    require(all(pins[key] != ISOLATED[key] for key in pins), "reused_proof")
    slot, attempt, result = documents(ROOT, pins)
    check_slot(slot, plan)
    require(slot["bridge_sha256"] == grant["bridge_sha256"], "bridge_slot")
    evidence(slot, attempt, result, plan["suites"], pins, start)
    return datetime.fromisoformat(result["end"])


def setup(grant, checks_end, start):
    require(checks_end <= datetime.fromisoformat(grant["status_checked_at"]) <= start, "status_order")
    require(datetime.fromisoformat(grant["deadline"]) == pilot.slot(grant["release"], "measurement", start),
            "deadline")
    resources(grant["setup_guard"], setup=True)


def measurement(grant, extension, start):
    earlier = read(continuation.EARLIER, extension["files"][str(continuation.EARLIER)])
    require(all(grant[key] == earlier[key] for key in extension["unchanged_grant_fields"])
            and "synthetic_floors" not in grant and "guard_override_keys" not in grant, "workload")
    require(counter(grant["status_exit"], 0) and datetime.fromisoformat(extension["prior_end"]) <
            datetime.fromisoformat(grant["status_checked_at"]) <= start, "fresh_status")


def registered(record):
    require(record["stage"] in ("synthetic", "measurement"), "stage")
    bundle = continuation.original_registered(record)
    reg, _, _, _, grant = bundle
    slot = reg if grant is None else grant
    plan = read(PLAN, slot["bridge_sha256"])
    links(slot, plan)
    prior, attempt, result = documents(isolated.ROOT, ISOLATED)
    extension = verify_sources(plan, prior)
    start = datetime.fromisoformat(record["start"])
    evidence(prior, attempt, result, extension["suites"], ISOLATED, start)
    if grant is None:
        require(record["stage"] == "synthetic", "synthetic_only")
        check_slot(reg, plan)
    else:
        require(record["stage"] == "measurement" and reg == read(
            continuation.ORIGINAL, extension["files"][str(continuation.ORIGINAL)]
        ), "original_worker")
        measurement(grant, extension, start)
        checks_end = bridge_proof(grant, plan, start)
        setup(grant, checks_end, start)
    return bundle


def supervisor(stage):
    require(stage in ("synthetic", "measurement"), "stage")
    return isolated.SyntheticSupervisor if stage == "synthetic" else continuation.Supervisor


def output(current, stage, name):
    require(current in ("synthetic", "measurement") and stage in pilot.WALL
            and name in ("attempt", "result"), "path")
    return (ROOT if current == stage else pilot.ROOT) / f"pilot.{stage}.{name}.json"


def main():
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(__file__).absolute() == ENTRY.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)
    option, *args = sys.argv[1:]
    worker = option == "--worker"
    stage = args[0] if worker else option.removeprefix("--go-")
    pilot.Supervisor = supervisor(stage)
    indices = ("0",) if stage == "synthetic" else ("0", "1", "2", "3")
    require((worker and len(args) == 5 and args[2] in indices) or
            (option == "--go-" + stage and len(args) == list(pilot.WALL).index(stage) + 2), "stage")
    pilot.LAUNCHER = ENTRY
    pilot.REGISTRATION = ROOT / "pilot.synthetic.slot.json" if stage == "synthetic" else continuation.ORIGINAL
    pilot.GRANT = ROOT / "pilot.measurement.slot.json"
    pilot.registered = registered
    pilot.path = lambda which, name: output(stage, which, name)
    if worker:
        if stage == "synthetic":
            pilot.checks = continuation.observed(pilot.checks)
        else:
            pilot.exclude_training_frontend = continuation.frontend
            pilot.verify_runtime = continuation.runtime
        return pilot.child(*args)
    return pilot.run(stage, *args)


if __name__ == "__main__":
    raise SystemExit(main())
