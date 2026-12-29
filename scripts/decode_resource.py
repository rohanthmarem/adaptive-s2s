from __future__ import annotations

import os
import resource
import signal
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_pilot as pilot
from scripts import decode_d18b_pool as pool
from scripts import decode_d18b_reserve as reserve
from scripts import decode_d18b_status as status
from scripts import decode_d19_veto as veto
from scripts.decode_d18_launch import interrupt
from scripts.decode_d18_pilot_guard import require

ROOT = Path("experiments/decode/d18c")
ENTRY = Path("scripts/decode_resource.py")
PLAN = ROOT / "registration.json"
SLOT = ROOT / "pilot.synthetic.slot.json"
OBSERVER = "7638f235ddf2fbf34e5c7470bbceb5f7cd474542a256bf5580dbd32322906eb6"
RECEIPT = {
    "slot": "423d38cbfd6890715965c1d49b4370b0efedb67ff8a14943ad94863b0990d1a2",
    "attempt": "3547f1031b95d1b14080fb918b4746c31ef1dc5b6f88fb14540817f848148658",
    "result": "eba65fa0106d4087309ec72e139b015bc971f94a8bf7da0b0d0aefb04963a9ff",
}
SUITES = {"tests.test_decode_resource": 13, "tests.test_decode_d18c": 28}


def initialize(actual, expected):
    require(sys.platform == "darwin" and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and Path(actual).absolute() == expected.absolute() and os.getpriority(os.PRIO_PROCESS, 0) == 19
            and not any(k.startswith("DYLD_") and v for k, v in os.environ.items()), "process")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, interrupt)


def protocol(pin, before):
    plan = veto.read(PLAN, pin)
    required = {str(ENTRY), "scripts/decode_d18c.py", "scripts/decode_d18c_guard.py", str(pilot.CONTROLLERS)}
    required.update(name.replace(".", "/") + ".py" for name in SUITES)
    require(plan["id"] == "D18c-D19-observer" and plan["suites"] == SUITES
            and plan["observer_sha256"] == OBSERVER and plan["observer_checks"] == RECEIPT
            and plan["synthetic_guard"] == reserve.contract(512) and required == set(plan["files"])
            and plan["files"][str(pilot.CONTROLLERS)] == reserve.SOURCE
            and plan["promotion"] is plan["authorized_at_registration"] is False, "resource_plan")
    pilot.verify(plan["files"])
    previous, earlier, refused = status.protocol(OBSERVER)
    slot, attempt, result = status.bridge.documents(status.ROOT, RECEIPT)
    require(slot["status_plan_sha256"] == OBSERVER and refused <= datetime.fromisoformat(slot["start"])
            and previous["files"][str(veto.PLAN)] == plan["d19"]["registration_sha256"], "observer_link")
    status.verify_receipt(slot, attempt, result, RECEIPT, before)
    return plan, earlier


def synthetic(record):
    slot = veto.read(SLOT, record["registration_sha256"])
    with patch.multiple(status, ENTRY=ENTRY, SUITES=SUITES):
        start = status.synthetic(slot)
    require(record["stage"] == "synthetic" and record["release"] == slot["start"]
            and record["prior_sha256"] is record["grant_sha256"] is None, "synthetic_only")
    plan, _ = protocol(slot["resource_plan_sha256"], start)
    return slot, plan, None, None, None


def reviewed(slot, before):
    pins = slot["resource_checks"]
    require(set(pins) == {"slot", "attempt", "result"} and slot["resource_go"] is True, "resource_checks")
    checks, attempt, result = status.bridge.documents(ROOT, pins)
    require(checks["resource_plan_sha256"] == slot["resource_plan_sha256"], "different_plan")
    plan, earlier = protocol(slot["resource_plan_sha256"], datetime.fromisoformat(checks["start"]))
    with patch.multiple(status, ENTRY=ENTRY, SUITES=SUITES):
        status.verify_receipt(checks, attempt, result, pins, before)
    return plan, earlier


def checked_status(supervisor, record, verify_setup):
    guard = supervisor.guard
    require(guard["launches"] == 0 and "preflight" in guard and "status_command" not in record, "setup_phase")
    pool.check_executable()
    record.update(status_command=list(pool.COMMAND), status_cli_sha256=pool.CLI_SHA,
                  status_owner=os.getpid(), setup_guard=guard)
    supervisor.admission()
    supervisor.sample()
    pool.collect(supervisor, record)
    supervisor.admission()
    supervisor.sample()
    verify_setup(guard)
    record.update(status_checked=True, setup_guard=deepcopy(guard))
    try:
        pool.verify(record)
    except BaseException:
        record["status_checked"] = False
        raise


def allocation_status(supervisor, record):
    require(record["stage"] == "allocation" and supervisor.guard["reserve"] == reserve.contract(512),
            "allocation_guard")
    slot = veto.read(veto.path("allocation", "slot"), record["slot_sha256"])
    start, _ = veto.window(slot, "allocation")
    plan, _ = reviewed(slot, start)
    require(slot["observer_entry"] == str(ENTRY) and plan["d19"] == {
        "worker": str(veto.ENTRY), "observer_entry": str(ENTRY), "registration_sha256": slot["registration_sha256"],
        "guard": reserve.contract(512), "wall_s": veto.WALL["allocation"], "identity_route_changed": False,
    }, "allocation_scope")
    record.update(observer_entry=str(ENTRY), resource_plan_sha256=slot["resource_plan_sha256"],
                  resource_checks=slot["resource_checks"])
    checked_status(supervisor, record, lambda guard: reserve.verify(guard, 512, launches=0))


def main():
    initialize(__file__, ENTRY)
    option, *args = sys.argv[1:]
    if option == "--go-allocation":
        require(len(args) == 1 and veto.fingerprint(args[0]), "allocation_arguments")
        with patch.object(veto, "pool", allocation_status):
            return veto.run("allocation", args[0])
    worker = option == "--worker"
    require((worker and len(args) == 5 and args[0] == "synthetic" and args[2] == "0")
            or (option == "--go-synthetic" and len(args) == 2), "synthetic_arguments")
    pilot.LAUNCHER = ENTRY
    pilot.path = lambda stage, name: ROOT / f"pilot.{stage}.{name}.json"
    pilot.registered = synthetic
    pilot.Supervisor = reserve.Supervisor
    pilot.Study = status.Controls
    if worker:
        pilot.checks = status.bridge.continuation.observed(veto.prior.checks)
        return pilot.child(*args)
    return pilot.run("synthetic", *args)


if __name__ == "__main__":
    raise SystemExit(main())
