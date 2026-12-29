from __future__ import annotations

import os
import resource
import signal
import sys
from datetime import datetime
from pathlib import Path
from threading import RLock

if __name__ == "__main__":
    sys.path.append(str(Path.cwd()))

from scripts import decode_d18_pilot as pilot
from scripts.decode_d18_launch import interrupt, locked, parse
from scripts.decode_d18_pilot_guard import require
from scripts.decode_d18b_shutdown import Supervisor, witness

ENTRY = Path("scripts/decode_d18b.py")
OLD = pilot.ROOT
ROOT = OLD.parent / "d18b"
PLAN = ROOT / "registration.json"
SYNTHETIC = ROOT / "pilot.synthetic.slot.json"
MEASUREMENT = ROOT / "pilot.measurement.slot.json"
ORIGINAL = OLD / "worker.registration.json"
EARLIER = OLD / "pilot.measurement.slot.json"
original_registered = pilot.registered
original_frontend = pilot.exclude_training_frontend
original_runtime = pilot.verify_runtime


def output(current, stage, name):
    require(current in ("synthetic", "measurement") and stage in pilot.WALL
            and name in ("result", "attempt"), "stage")
    return (ROOT if current == stage else OLD) / f"pilot.{stage}.{name}.json"


def synthetic_rules(slot, original, plan):
    require(slot["guard"] == original["guard"] and slot["files"] == original["files"]
            and slot["suites"] == plan["suites"] and original["suites"].items() <= slot["suites"].items(),
            "synthetic_rules")


def completed(slot, plan, start):
    result = parse(locked(output("synthetic", "synthetic", "result"), slot["synthetic_result_sha256"]))
    attempt = parse(locked(output("synthetic", "synthetic", "attempt"), result["attempt_sha256"]))
    require(all(result[key] == value for key, value in attempt.items()), "checks_attempt")
    pilot.validate_prior(result, "synthetic", slot["synthetic_slot_sha256"], start)
    prior = parse(locked(SYNTHETIC, slot["synthetic_slot_sha256"]))
    require(prior["continuation_sha256"] == slot["continuation_sha256"]
            and prior["starts"]["synthetic"] == result["release"]
            and result["data"] == {"tests": sum(plan["suites"].values()), "failures": 0, "errors": 0,
                                   "skipped": 0, "catalog_opens": 0}
            and len(result["guard"]["departures"]) == 1
            and result["guard"]["departures"][0]["empty"] == 2, "synthetic_result")


def registered(record):
    reg, study, proposal, previous, grant = original_registered(record)
    slot = grant if grant is not None else reg
    plan = parse(locked(PLAN, slot["continuation_sha256"]))
    require(plan["id"] == "D18b" and slot["explicit_go"] is True
            and plan["guard"] == study["guard"] and plan["promotion"] is False, "continuation")
    pilot.verify(plan["files"])
    old = parse(locked(ORIGINAL, plan["files"][str(ORIGINAL)]))
    earlier = parse(locked(EARLIER, plan["files"][str(EARLIER)]))
    pilot.verify(earlier["files"])
    if grant is None:
        require(record["stage"] == "synthetic", "no_new_inputs")
        synthetic_rules(reg, old, plan)
    else:
        require(record["stage"] == "measurement" and reg == old
                and all(grant[key] == earlier[key] for key in plan["unchanged_grant_fields"]), "workload")
        start = datetime.fromisoformat(record["start"])
        completed(grant, plan, start)
        require(grant["status_exit"] == 0 and datetime.fromisoformat(plan["prior_end"]) <
                datetime.fromisoformat(grant["status_checked_at"]) <= start, "fresh_status")
    return reg, study, proposal, previous, grant


def observed(execute, inspect=witness):
    def run(*args, **kwargs):
        result = execute(*args, **kwargs)
        return result | {"departure": inspect()}

    return run


def frontend():
    original_frontend()
    from scripts import decode_d18_paced as paced

    paced.measure = observed(paced.measure)


def runtime(whisper):
    from tqdm import tqdm

    tqdm.set_lock(RLock())
    original_runtime(whisper)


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
    require(stage in ("synthetic", "measurement") and (
        (worker and len(args) == 5) or (option == "--go-" + stage and len(args) == list(pilot.WALL).index(stage) + 2)
    ), "stage")
    pilot.LAUNCHER = ENTRY
    pilot.REGISTRATION = SYNTHETIC if stage == "synthetic" else ORIGINAL
    pilot.GRANT = MEASUREMENT
    pilot.registered = registered
    pilot.path = lambda which, name: output(stage, which, name)
    pilot.Supervisor = Supervisor
    if worker:
        if stage == "synthetic":
            pilot.checks = observed(pilot.checks)
        else:
            pilot.exclude_training_frontend = frontend
            pilot.verify_runtime = runtime
        return pilot.child(*args)
    return pilot.run(stage, *args)


if __name__ == "__main__":
    raise SystemExit(main())
