from __future__ import annotations

import argparse
import fcntl
import os
import signal
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from ..cadence import analysis, cohort, plan, run
from ..zero import resources
from . import panel, protocol, report
from .protocol import IMPLEMENTATION, LOCK, MODULE, PANEL, PREPARE, PRIVATE, ROOT, STAGES, source, stamp

SUPERVISE = resources.supervise
RUNTIME = run.runtime


def supervise(guard, destination, action, block, arm):
    with patch.object(resources, "MODULE", MODULE):
        return SUPERVISE(guard, destination, action, block, arm)


def runtime(action):
    if action == "prepare":
        protocol.verify_files(source.read(LOCK)["files"], prepare=True)
    else:
        require_success("prepare")
    return RUNTIME(action)


def record(stage, tag):
    return ROOT / f"{stage}.{tag}.json"


def result_path(stage):
    return LOCK if stage == "register" else ROOT / f"{stage}.json"


def attempt(stage):
    value = source.read(record(stage, "attempt"))
    previous = None if stage == "register" else source.digest(record(STAGES[STAGES.index(stage) - 1], "valid"))
    if (
        value["grant"] != protocol.grant_for(stage) or value["stage"] != stage
        or previous != value["predecessor"]
        or value["preregistration"] != source.digest(protocol.REGISTRY)
        or record(stage, "interrupted").exists() or record(stage, "failure").exists()
    ):
        raise ValueError("Invalid or interrupted stage")
    return value


def require_success(stage):
    validity = source.read(record(stage, "valid"))
    receipt = source.digest(result_path(stage))
    grant = attempt(stage)["grant"]
    if (
        validity["stage"] != stage or validity["result"] != receipt
        or validity["attempt"] != source.digest(record(stage, "attempt"))
    ):
        raise ValueError("Stage receipt no longer matches its attempt")
    protocol.validate_slot(
        stage, grant, source.digest(protocol.REGISTRY), datetime.fromisoformat(validity["utc"])
    )
    if stage == "register":
        protocol.verify()
    else:
        finish = source.read(PRIVATE / stage / "finish.json")
        if (
            finish != source.read(record(stage, "completion")) or finish["result"] != receipt
            or (PRIVATE / stage / "failure.json").exists() or (PRIVATE / stage / "child_error.json").exists()
        ):
            raise ValueError("Incomplete worker sequence")
        protocol.limits.check(finish["guard"])
    return validity


def rejected(stage, error):
    frame = error.__traceback__
    while frame.tb_next:
        frame = frame.tb_next
    result = {
        "stage": stage, "utc": stamp(), "attempt": source.digest(record(stage, "attempt")),
        "error": type(error).__name__, "module": Path(frame.tb_frame.f_code.co_filename).name,
        "reason": str(error) if isinstance(error, SystemExit) else None,
        "line": frame.tb_lineno, "eligible": False, "scored_pairs": 0, "retry": False,
        "partial_journals": "retained_unscored",
    }
    failure = record(stage, "failure")
    if failure.is_file():
        result["supervisor_failure_sha256"] = source.digest(failure)
    source.freeze(record(stage, "interrupted"), result)


def execute(stage):
    previous = STAGES[STAGES.index(stage) - 1] if stage != "register" else None
    if previous is not None:
        require_success(previous)
    grant = protocol.grant_for(stage)
    protocol.slot(stage)
    source.freeze(record(stage, "attempt"), {
        "stage": stage, "utc": stamp(), "pid": os.getpid(), "grant": grant,
        "preregistration": source.digest(protocol.REGISTRY),
        "predecessor": None if previous is None else source.digest(record(previous, "valid")),
        "retry": False, "requires_valid_receipt": True,
    })
    try:
        if stage == "register":
            protocol.register()
            protocol.verify()
        else:
            run.execute(stage)
        protocol.slot(stage)
        attempt(stage)
        source.freeze(record(stage, "valid"), {
            "stage": stage, "utc": stamp(), "attempt": source.digest(record(stage, "attempt")),
            "result": source.digest(result_path(stage)),
        })
        validity = require_success(stage)
        print("sealed", stage, validity["result"])
    except BaseException as error:
        rejected(stage, error)
        raise


def dispatch(stage, block, arm):
    if block is not None:
        if (
            stage == "register" or record(stage, "valid").exists()
            or attempt(stage)["pid"] != os.getppid()
        ):
            raise SystemExit("Expected current guarded supervisor")
        run.child(stage, block, arm)
        return
    signal.signal(signal.SIGTERM, run.interrupt)
    with IMPLEMENTATION.open() as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(stage)


def main():
    sys.addaudithook(protocol.exclude)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("block", nargs="?", type=int)
    parser.add_argument("arm", nargs="?")
    args = parser.parse_args()
    protocol.slot(args.stage)
    if (
        not sys.dont_write_bytecode or bool(sys.flags.no_site) != (args.stage == "register")
        or os.getpriority(os.PRIO_PROCESS, 0) != 19
        or Path.home() != plan.HOME.resolve(strict=True)
        or (Path(os.environ["HF_HOME"]) / "hub").resolve(strict=True)
        != (plan.HOME / ".cache/huggingface/hub").resolve(strict=True)
    ):
        raise SystemExit("Expected the registered isolated offline command")
    if args.stage == "register":
        dispatch(args.stage, args.block, args.arm)
        return
    with (
        patch.multiple(plan, ROOT=ROOT, PRIVATE=PRIVATE, LOCK=LOCK, slot=protocol.slot, verify=protocol.verify),
        patch.multiple(run, ROOT=ROOT, PRIVATE=PRIVATE, runtime=runtime),
        patch.multiple(
            cohort, HOME=PREPARE, PANEL=PANEL, worker=panel.worker, load=panel.load, validate=panel.validate,
        ),
        patch.object(analysis, "compare", report.compare),
        patch.object(resources, "supervise", supervise),
    ):
        dispatch(args.stage, args.block, args.arm)


if __name__ == "__main__":
    main()
