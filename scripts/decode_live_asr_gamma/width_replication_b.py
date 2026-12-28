from __future__ import annotations

import sys
from unittest.mock import patch

from . import width_replication as trial
from .width import plan

ROOT = trial.ROOT.with_name("width_replication_b")
OUT = trial.OUT.with_name(ROOT.name)
PLAN = ROOT / "protocol.json"
ENTRY = plan.CODE.parent / "width_replication_b.py"
REGISTRATION = plan.source.read(PLAN)
LOCK = REGISTRATION["frozen"]
RECEIPTS = LOCK["receipts"]
SPEC = trial.SPEC | {"authority_utc": REGISTRATION["runner_utc"]}


def dependency(stage):
    if stage != "second":
        raise ValueError("Only the unobserved second pass is authorized")
    return RECEIPTS["first.valid.json"]


def code():
    evidence = {str(trial.ROOT / name): digest for name, digest in RECEIPTS.items()}
    plan.verify(evidence)
    original = trial.code()
    for stage, key in (("first", "sealed_first"), ("second", "second")):
        attempt = plan.source.read(trial.ROOT / f"{stage}.attempt.json")
        predecessor = LOCK["prior_build_valid_sha256"] if stage == "first" else dependency(stage)
        if (
            attempt["stage"] != stage or attempt["predecessor"] != predecessor
            or attempt["files"] != original or attempt["protocol"] != RECEIPTS["protocol.json"]
            or attempt["slot"] != trial.SPEC["authority_utc"][stage]
            or attempt["order"] != REGISTRATION["design"][key]
            or attempt["order"] != [list(pair) for pair in plan.schedule(stage)]
        ):
            raise ValueError("Changed prior inputs or worker order")
    valid = plan.source.read(trial.ROOT / "first.valid.json")
    stop = plan.source.read(trial.ROOT / "second.failure.json")
    if (
        len(original) != LOCK["scripts_and_dependencies"]
        or original[str(trial.ENTRY)] != LOCK["replication_entry_sha256"]
        or trial.RECEIPTS["build.valid.json"] != LOCK["prior_build_valid_sha256"]
        or valid["stage"] != "first" or valid["attempt"] != RECEIPTS["first.attempt.json"]
        or valid["result"] != RECEIPTS["first.json"] or (trial.ROOT / "first.failure.json").exists()
        or stop["stage"] != "second" or stop["attempt"] != RECEIPTS["second.attempt.json"]
        or stop["reason"] != "Preflight blocked: swap" or stop["logs"] or stop["observations"]
        or stop["decision"] is not None or (trial.ROOT / "second.valid.json").exists()
        or (trial.ROOT / "second.json").exists()
    ):
        raise ValueError("Expected verified A and a preflight-only B refusal")
    plan.limits.check(valid["guard"])
    return original | evidence | {str(path): plan.source.digest(path) for path in (PLAN, ENTRY)}


def main():
    if sys.argv[1:2] != ["second"]:
        raise SystemExit("Only pass B is registered")
    trial.verify_guard()
    with patch.multiple(
        plan, ROOT=ROOT, OUT=OUT, API=trial.previous.OUT / "api", PLAN=PLAN, SPEC=SPEC, code=code,
        GUARD=trial.GUARD, Preflight=trial.Preflight, MODULE="decode_live_asr_gamma.width_replication_b",
        STAGES=("first", "second"),
    ):
        plan.slot("second")
        from .width import run

        with (
            patch.object(run, "dependency", dependency),
            patch.object(run.pilot.replay, "build_id", trial.build_id),
            patch.multiple(run.analysis, ROOT=trial.ROOT, OUT=trial.OUT),
        ):
            run.main()


if __name__ == "__main__":
    main()
