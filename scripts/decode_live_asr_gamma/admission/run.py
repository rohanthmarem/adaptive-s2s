from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from .instrument import instrument
from .report import report

ROOT = Path("experiments/decode/live_asr/gamma/admission")
OUT = Path("out/decode/live_asr/gamma/admission")
PLAN = ROOT / "protocol.json"
SLOT = ROOT / "census.slot.json"
MODULE = "decode_live_asr_gamma.admission.run"
STAGE = "census"


def validate_slot(grant, digest, at):
    times = grant["approved_utc"]
    left, right = map(datetime.fromisoformat, times)
    if (
        grant["stage"] != STAGE or grant["protocol"] != digest or grant["host_clear"] is not True
        or left.tzinfo != UTC or right.tzinfo != UTC or not left <= at < right
        or (right - left).total_seconds() > 420
    ):
        raise SystemExit("No current census clearance")
    return times


def slot(stage):
    if stage != STAGE or not SLOT.is_file():
        raise SystemExit("Unassigned census")
    times = validate_slot(json.loads(SLOT.read_bytes()), hashlib.sha256(PLAN.read_bytes()).hexdigest(), datetime.now(UTC))
    os.environ["DECODE_LIVE_ASR_FROM"], os.environ["DECODE_LIVE_ASR_UNTIL"] = times
    return times


def schedule(stage):
    if stage != STAGE:
        raise ValueError("Unregistered action")
    return [(-1, "zero")]


def offline(event, args):
    if event in ("socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto"):
        raise PermissionError("Offline native census")
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0]).casefold().replace("-", "").replace("_", "")
        if any(token in path for token in ("hcrc", "maptask", "icsi", "/held/", "/heldout/")):
            raise PermissionError("Outside the registered development panel")
        root = "out/decode/liveasr/gamma/"
        if root in path and "/work/" in path and root + "admission/work/" not in path:
            raise PermissionError("Previous worker journals are excluded")


def stability(guard):
    began = monotonic()
    with subprocess.Popen(
        ["vm_stat", "-c", "14", "1"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
    ) as events:
        try:
            for line in events.stdout:
                if line.lstrip()[:1].isdigit():
                    guard.require()
                    elapsed = monotonic() - began
                    if elapsed >= 10:
                        return elapsed
        finally:
            if events.poll() is None:
                events.terminate()
    raise SystemExit("Incomplete stability checks")


def main():
    if sys.argv[1:] not in ([STAGE], [STAGE, "-1", "zero"]):
        raise SystemExit("Use the registered census only")
    slot(STAGE)
    sys.addaudithook(offline)
    spec = json.loads(PLAN.read_bytes())
    for filename, expected in spec["source_sha256"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise SystemExit("Changed census dependency " + filename)

    from .. import width_replication as trial
    from ..width import plan
    from .status import PreflightStatus, local_status

    trial.verify_guard()

    class Preflight(trial.Preflight):
        def start(self):
            self.require()
            receipt = {}
            try:
                with local_status(OUT / "status", spec["local_status_sha256"]):
                    PreflightStatus(self, trial.GUARD, receipt).status()
            finally:
                plan.source.freeze(ROOT / "census.status.json", receipt)
            self.require()
            self.stable = stability(self)
            plan.limits.check(self.record(), preflight=True)

    def code():
        plan.verify(spec["source_sha256"])
        if trial.build_id() != spec["runtime"]["library_sha256"]:
            raise ValueError("Changed prior native binary")
        return trial.code() | spec["source_sha256"] | {str(p): plan.source.digest(p) for p in (PLAN, SLOT)}

    def dependency(stage):
        schedule(stage)
        return trial.RECEIPTS["build.valid.json"]

    with patch.multiple(
        plan, ROOT=ROOT, OUT=OUT, API=trial.previous.OUT / "api", PLAN=PLAN, code=code,
        GUARD=trial.GUARD, Preflight=Preflight, MODULE=MODULE, slot=slot, schedule=schedule, STAGES=(STAGE,),
    ):
        from ..width import run

        original = run.pilot.telemetry.records

        def records(base, arm):
            return instrument(original(base, arm))

        with (
            patch.object(run, "dependency", dependency),
            patch.object(run.pilot.replay, "build_id", trial.build_id),
            patch.object(run.pilot.telemetry, "records", records),
            patch.object(run.analysis, "comparison", partial(report, spec["scope"])),
        ):
            run.main()


if __name__ == "__main__":
    main()
