from __future__ import annotations

import fcntl
import json
import os
import signal
import sys
from datetime import datetime
from unittest.mock import patch

from scripts.local_gpu import acquire_gpu

from . import guard as primary
from .capture_io import (
    ARCHIVE, COUNT, HERE, INDEX, JOURNAL, OUTPUT, REGISTRATION, REQUESTS, ROOT, SUMMARY,
    accounting, digest, registration, require, verify,
)
from .continuation import Status

protected = primary.protected
START = datetime.fromisoformat("2026-12-28T15:27:00+00:00")
END = datetime.fromisoformat("2026-12-28T15:42:30+00:00")
MAX_MIB = 5120
LABEL = "V11 default validation capture"


class CaptureReservation(protected.Reservation):
    def check(self, child=None, *, launch=False):
        super().check(child, launch=launch)
        if self.first.available_gib < 12 or self.last.available_gib < (12 if launch else 9):
            raise SystemExit("V11 headroom")
        if (self.end - protected.utc()).total_seconds() <= 3:
            raise SystemExit("V11 hard stop")


def verified_seal(metadata, binding):
    require(
        metadata["resolved"] == COUNT and not metadata["unfinished"] and metadata["complete_lines"],
        "Incomplete capture",
    )
    summary = primary.read(SUMMARY)
    require(
        summary["counts"] == metadata and summary["registration"] == binding
        and summary["coverage"] is None and ARCHIVE.stat().st_size <= 8 * 1024 * 1024,
        "Invalid capture receipt",
    )
    for path in (ARCHIVE, INDEX, JOURNAL):
        verify(path, summary["digests"][path.name])
    return summary | {"seal_sha256": digest(SUMMARY)}


def execute():
    now = protected.utc()
    require(START <= now < END, "Outside capture slot")
    require(sys.flags.no_site and os.getpriority(os.PRIO_PROCESS, 0) == 19, "Need isolated supervisor")
    require(not OUTPUT.exists() and not (HERE / "result.json").exists(), "Prior capture")
    receipt = dict(
        start=now.isoformat(), registration=digest(REGISTRATION), status_guard={},
        failure=None, seal=None, coverage=None, promotion=False,
    )
    protected.write(HERE / "attempt.json", receipt)
    guard = None
    try:
        plan = registration()
        require(
            plan["window"] == [START.isoformat(), END.isoformat()] and plan["limits"]["cap_mib"] == MAX_MIB,
            "Unapproved window or resource cap",
        )
        with patch.object(protected, "bounds", return_value=(START, END, MAX_MIB)):
            guard = CaptureReservation("measure")
        guard.check(launch=True)
        status = Status(guard, receipt["status_guard"])
        status.spec["free_inactive_gib"] = [12]
        status.status()
        guard.preflight()
        guard.env.update(
            SYNTHESIS_CAPTURE_PARENT=str(os.getpid()),
            PYTHONPATH=os.pathsep.join(str(ROOT / name) for name in plan["python_path"]),
            HF_HUB_DISABLE_PROGRESS_BARS="1", ARROW_NUM_THREADS="1", POLARS_MAX_THREADS="1",
        )
        with acquire_gpu(LABEL):
            guard.check(launch=True)
            OUTPUT.mkdir(mode=0o700)
            REQUESTS.mkdir(mode=0o700)
            protected.write(HERE / "authorized.json", {
                "registration": receipt["registration"], "parent": os.getpid(),
                "preflight": guard.receipt(), "account_check": receipt["status_guard"],
            })
            guard.command("capture", [sys.executable, "-B", "-u", "-m", primary.PACKAGE + ".capture"])
        guard.check()
        registration()
        sealed = verified_seal(accounting(check_files=True), receipt["registration"])
        guard.check()
        receipt["seal"] = sealed
    except BaseException as error:
        receipt["failure"] = type(error).__name__ + ": " + str(error)
        raise
    finally:
        if guard is not None:
            receipt.update(guard.receipt())
        try:
            receipt["counts"] = accounting()
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            receipt["counts"] = {"logical": COUNT, "invalid_ledger": type(error).__name__}
            receipt["failure"] = receipt["failure"] or "Invalid capture ledger"
            receipt["seal"] = None
        receipt["released"] = protected.utc().isoformat()
        protected.write(HERE / "result.json", receipt)
        print("V11 capture release", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, primary.stop)
    with (ROOT / "experiments/decode/live_asr/implementation.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute()
