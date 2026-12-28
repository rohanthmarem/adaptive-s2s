from __future__ import annotations

import inspect
import resource
from time import monotonic
from unittest.mock import patch

from . import width_recovery as previous
from .cadence_paired_exploratory import LAUNCH_GIB, resources
from .width import plan

ROOT = plan.ROOT.with_name("width_replication")
OUT = plan.OUT.with_name(ROOT.name)
PLAN = ROOT / "protocol.json"
ENTRY = plan.CODE.parent / "width_replication.py"
TRIAL = plan.source.read(PLAN)
RECEIPTS = TRIAL["receipts"]
FILE_GIB = TRIAL["launch_file_backed_gib"]
GUARD = plan.GUARD | {"launch_file_backed_gib": FILE_GIB}
SPEC = plan.SPEC | {
    "authority_utc": TRIAL["runner_utc"],
    "safety": plan.SPEC["safety"] | {"preflight_file_gib": FILE_GIB},
}


class Preflight(plan.Preflight):
    def observe(self, peak=0):
        reason = resources.base.Guard.observe(self, peak)
        files, self.outs = resources.counters(self.slot.memory.stats)
        if self.samples == 0:
            self.first = monotonic()
            if abs(files - self.file) > 0.25:
                return "counter_mismatch"
        self.samples += 1
        self.file = files
        self.minimum = min(self.minimum, self.file)
        if reason:
            return reason
        if self.max_level != 1 or self.slot.minimum_gb < LAUNCH_GIB or self.minimum < FILE_GIB:
            return "insufficient_preflight_headroom"
        if self.outs != self.initial or self.growth > 0 or self.slot.minimum_swap_mib < 800:
            return "swap"
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= (400 if self.preparing else 2016) * 2**20:
            return "resident_cap"
        return None


def verify_guard():
    original = inspect.getsource(plan.Preflight.observe)
    if (
        FILE_GIB != 4.9 or plan.GUARD["launch_file_backed_gib"] != 5.3
        or original.replace("self.minimum < 5.3", "self.minimum < FILE_GIB") != inspect.getsource(Preflight.observe)
        or GUARD["preflight_available_gib"] != LAUNCH_GIB or LAUNCH_GIB != 9.9
        or GUARD["each_worker_launch_available_gib"] != LAUNCH_GIB
        or GUARD["running_file_backed_gib"] != 4 or GUARD["live_available_gib"] != 8.9
        or GUARD["max_mib"] - GUARD["cutoff_margin_mib"] != 2016
        or GUARD["swap_growth_mib"] or GUARD["preflight_growth_mib"] or GUARD["new_swapouts"]
        or GUARD["pressure"] != 1 or GUARD["swap_free_mib"] != 800
    ):
        raise ValueError("Expected only the approved file-backed launch adjustment")


def build_id():
    return plan.source.read(previous.ROOT / "build.json")["data"]["build"]["library"]


def code():
    proofs = {str(previous.ROOT / name): digest for name, digest in RECEIPTS.items()}
    plan.verify(proofs)
    locked = previous.code()
    build = plan.source.read(previous.ROOT / "build.attempt.json")
    valid = plan.source.read(previous.ROOT / "build.valid.json")
    run = plan.source.read(previous.ROOT / "first.attempt.json")
    stop = plan.source.read(previous.ROOT / "first.failure.json")
    if (
        build["files"] != locked or run["files"] != locked
        or build["protocol"] != RECEIPTS["protocol.json"] or run["protocol"] != build["protocol"]
        or valid["attempt"] != RECEIPTS["build.attempt.json"] or valid["result"] != RECEIPTS["build.json"]
        or build_id() != TRIAL["library_sha256"]
        or run["predecessor"] != RECEIPTS["build.valid.json"] or stop["attempt"] != RECEIPTS["first.attempt.json"]
        or stop["reason"] != "Launch blocked launch_file_backed" or stop["decision"] is not None
        or stop["observations"] != {"-1_zero.jsonl": 36}
    ):
        raise ValueError("Changed build, registration, inputs or previous exposure")
    plan.limits.check(valid["guard"])
    return locked | proofs | {str(path): plan.source.digest(path) for path in (PLAN, ENTRY)}


def main():
    verify_guard()
    code()
    with patch.multiple(
        plan, ROOT=ROOT, OUT=OUT, API=previous.OUT / "api", PLAN=PLAN, SPEC=SPEC, code=code,
        GUARD=GUARD, Preflight=Preflight, MODULE="decode_live_asr_gamma.width_replication",
        STAGES=("first", "second"),
    ):
        from .width import run

        if (
            run.analysis.ROOT != ROOT or run.analysis.OUT != OUT
            or run.pilot.ROOT != ROOT or run.pilot.API != previous.OUT / "api"
        ):
            raise ValueError("Expected isolated observations and verified prior binary")
        verify_predecessor = run.dependency

        def dependency(stage):
            if stage == "first":
                return RECEIPTS["build.valid.json"]
            return verify_predecessor(stage)

        with patch.object(run, "dependency", dependency), patch.object(run.pilot.replay, "build_id", build_id):
            run.main()


if __name__ == "__main__":
    main()
