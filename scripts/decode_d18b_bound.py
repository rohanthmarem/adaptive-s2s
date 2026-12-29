from __future__ import annotations

import os
import resource
import signal
import sys
from datetime import datetime
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_pilot as pilot
from scripts import decode_d18b_bridge as bridge
from scripts import decode_d18b_bridge_slot as success
from scripts.decode_d18_launch import interrupt
from scripts.decode_d18_pilot_guard import require

ENTRY = Path("scripts/decode_d18b_bound.py")
PLAN = success.ROOT / "binding.json"
OUTPUT = success.ROOT / "binding"
PINS = {
    "bridge_sha256": "d2f666bef83868b9895fc41574bc8401841a655d70b60a87b1c82116c45a7ed9",
    "bridge_slot_sha256": "fae9f28e5f3490fa67dc5952cf5fa2066f880f3404bb6e57046d0047d990b143",
    "bridge_attempt_sha256": "d96b5b8e89366044f746ee16aa8a069febdf0ea579f7a7b81ea7d9e920a618de",
    "bridge_result_sha256": "90699fe9f76660fba6a42b38f11a99a307d8b052a41ed6246d18817ac87e951c",
}


def at_success(function, *args):
    previous = bridge.ROOT
    try:
        bridge.ROOT = success.ROOT
        return function(*args)
    finally:
        bridge.ROOT = previous


def validate(plan, grant):
    original = bridge.read(bridge.PLAN, PINS["bridge_sha256"])
    require(plan["id"] == "D18b-r1" and plan["entry"] == str(ENTRY) and plan["promotion"] is False
            and plan["proof_root"] == str(success.ROOT) and plan["guard"] == original["guard"]
            and plan["slot_commit"] == "be61a09c" and plan["result_commit"] == "e1ca52c2"
            and plan["cap_mib"] == pilot.CAP and plan["wall_s"] == pilot.WALL, "binding")
    require(PINS.items() <= plan["links"].items() and plan["links"].items() <= grant.items(), "binding_links")
    bridge.links(grant, original)
    slot = bridge.read(success.ROOT / "pilot.synthetic.slot.json",
                       PINS["bridge_slot_sha256"])
    required = {str(p) for p in (ENTRY, success.ENTRY, bridge.ENTRY, bridge.PLAN)}
    required.add("tests/test_decode_d18b_bound.py")
    require(plan["suites"] == {"tests.test_decode_d18b_bound": 10}
            and plan["synthetic_floors"] == bridge.isolated.FLOORS, "binding_suite")
    receipts = {str(success.ROOT / f"pilot.synthetic.{key}.json"): PINS["bridge_" + key + "_sha256"]
                for key in bridge.ISOLATED}
    require(receipts.items() <= plan["files"].items() and original["files"].items() <= plan["files"].items(),
            "binding_files")
    result = bridge.read(success.ROOT / "pilot.synthetic.result.json", PINS["bridge_result_sha256"])
    require(result["end"] == plan["checks_end"], "binding_order")
    require(slot["slot_launcher"] == str(success.ENTRY) and slot["previous_commit"] == "3a2dbe6c"
            and slot["previous_reason"] == "other_job" and slot["previous_launches"] == 0
            and slot["previous_member_known"] is False and required <= plan["files"].keys()
            and slot["slot_files"].items() <= plan["files"].items(), "previous_receipts")
    pilot.verify(plan["files"])
    return original


def check_scope(slot, plan):
    worker = bridge.read(bridge.continuation.ORIGINAL, plan["files"][str(bridge.continuation.ORIGINAL)])
    require(slot["files"] == worker["files"] and slot["guard"] == plan["guard"]
            and slot["cap_mib"] == pilot.CAP and slot["wall_s"] == pilot.WALL
            and slot["id"] == "D18-CPU-WORKER" and plan["links"].items() <= slot.items(), "binding_scope")
    require(slot["entry"] == str(ENTRY) and slot["stage"] == "synthetic" and slot["explicit_go"] is True
            and slot["synthetic_only"] is True and slot["pilot_authorized"] is False
            and slot["suites"] == plan["suites"] and slot["required_checks"] == sum(plan["suites"].values())
            and slot["synthetic_floors"] == bridge.isolated.FLOORS and slot["cpu_only"] is True
            and slot["controllers_absent"] is True and slot["stop_on_first_failure"] is True
            and bridge.counter(slot["attempts"], 1) and bridge.counter(slot["retries"], 0), "binding_checks")


def check_evidence(slot, attempt, result, plan, grant, pins):
    check_scope(slot, plan)
    require(slot["binding_sha256"] == grant["binding_sha256"]
            and datetime.fromisoformat(plan["checks_end"]) <= datetime.fromisoformat(slot["starts"]["synthetic"]),
            "binding_checks_plan")
    checked_at = datetime.fromisoformat(grant["status_checked_at"])
    bridge.evidence(slot, attempt, result, plan["suites"], pins, checked_at)


def registered(record):
    stage = record["stage"]
    require(stage in ("synthetic", "measurement"), "stage")
    start = datetime.fromisoformat(record["start"])
    if stage == "measurement":
        bundle = at_success(bridge.registered, record)
        grant = bundle[-1]
        plan = bridge.read(PLAN, grant["binding_sha256"])
        validate(plan, grant)
        pins = {k: grant["binding_" + k + "_sha256"] for k in bridge.ISOLATED}
        slot, attempt, result = bridge.documents(OUTPUT, pins)
        check_evidence(slot, attempt, result, plan, grant, pins)
        return bundle
    bundle = bridge.continuation.original_registered(record)
    slot = bundle[0]
    plan = bridge.read(PLAN, slot["binding_sha256"])
    original = validate(plan, slot)
    check_scope(slot, plan)
    prior, attempt, result = bridge.documents(bridge.isolated.ROOT, bridge.ISOLATED)
    extension = bridge.verify_sources(original, prior)
    require(datetime.fromisoformat(slot["deadline"]) == pilot.slot(record["release"], stage, start)
            and datetime.fromisoformat(plan["checks_end"]) <= datetime.fromisoformat(record["release"]),
            "binding_slot_time")
    bridge.evidence(prior, attempt, result, extension["suites"], bridge.ISOLATED, start)
    at_success(bridge.bridge_proof, slot, original, start)
    return bundle


def output(current, stage, name):
    require(current in ("synthetic", "measurement") and stage in pilot.WALL
            and name in ("attempt", "result"), "path")
    return (OUTPUT if current == stage else pilot.ROOT) / f"pilot.{stage}.{name}.json"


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
    pilot.Supervisor = bridge.supervisor(stage)
    indices = ("0",) if stage == "synthetic" else ("0", "1", "2", "3")
    require((worker and len(args) == 5 and args[2] in indices) or
            (option == "--go-" + stage and len(args) == list(pilot.WALL).index(stage) + 2), "stage")
    pilot.LAUNCHER = ENTRY
    pilot.REGISTRATION = OUTPUT / "pilot.synthetic.slot.json" if stage == "synthetic" else bridge.continuation.ORIGINAL
    pilot.GRANT = OUTPUT / "pilot.measurement.slot.json"
    pilot.registered = registered
    pilot.path = lambda which, name: output(stage, which, name)
    if worker:
        if stage == "synthetic":
            pilot.checks = bridge.continuation.observed(pilot.checks)
        else:
            pilot.exclude_training_frontend = bridge.continuation.frontend
            pilot.verify_runtime = bridge.continuation.runtime
        return pilot.child(*args)
    return pilot.run(stage, *args)


if __name__ == "__main__":
    raise SystemExit(main())
