from __future__ import annotations

import argparse
import fcntl
import os
import resource
import signal
import sys
from pathlib import Path
from unittest.mock import patch

from guard_spoken_reasoning import THREAD_LIMITS

from ..cadence.run import interrupt
from ..zero import resources
from . import plan
from .plan import HOME, OUT, PLAN, PREFIX, ROOT, SPEC, limits, source, stamp


def record(stage, tag=None):
    return ROOT / (f"{stage}.{tag}.json" if tag else f"{stage}.json")


def work(stage):
    return OUT / "work" / stage


def schedule(stage):
    if stage == "build":
        return [(-1, "compile")]
    design = SPEC["design"]
    return [
        ({"A": 0, "B": 1, "AB": -1}[block], arm)
        for block, arm in design["pilot" if stage == "pilot" else "conditional_timing"]
    ]


def dependency(stage):
    if stage == "build":
        return None
    previous = "build" if stage == "pilot" else "pilot"
    success = source.read(record(previous, "valid"))
    attempt = source.read(record(previous, "attempt"))
    if (
        success["result"] != source.digest(record(previous))
        or success["attempt"] != source.digest(record(previous, "attempt"))
        or success["stage"] != previous or record(previous, "failure").exists()
        or attempt["protocol"] != source.digest(PLAN)
        or attempt["predecessor"] != dependency(previous)
    ):
        raise ValueError("Missing or changed prior evidence")
    plan.verify(attempt["files"])
    limits.check(success["guard"])
    if stage == "paired":
        result = source.read(record("pilot"))["data"]
        if not result["eligible"] or not all(result["checks"].values()):
            raise SystemExit("Compaction did not qualify")
    return source.digest(record(previous, "valid"))


def child(stage, block, arm):
    destination = work(stage) / f"{block}_{arm}.json"
    seal = source.read(work(stage) / "seal.json")
    attempt = source.read(record(stage, "attempt"))
    if (
        os.getpgrp() != os.getpid() or os.environ.get(PREFIX + "PARENT") != str(os.getppid())
        or attempt["pid"] != os.getppid() or attempt["slot"] != plan.slot(stage)
        or seal["attempt"] != source.digest(record(stage, "attempt"))
        or os.environ.get(PREFIX + "RESULT") != str(destination) or destination.exists()
        or (block, arm) not in schedule(stage) or seal["stage"] != stage
        or not destination.with_suffix(".start.json").exists()
        or record(stage, "failure").exists() or record(stage, "valid").exists()
        or any(os.environ.get(k) != "1" for k in THREAD_LIMITS)
        or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider"
        or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.environ.get("INKLING_SPEECH") != "onnx" or "ADAPTIVE_PREFIX_PROBE" in os.environ
        or attempt["files"] != plan.code() or attempt["predecessor"] != dependency(stage)
    ):
        raise SystemExit("Expected a fresh guarded worker")
    try:
        if stage == "build":
            from . import build

            data = build.run()
        else:
            from . import pilot

            data = pilot.observe(destination, block, arm)
        plan.slot(stage)
        source.freeze(destination, data)
    except BaseException as error:
        source.freeze(work(stage) / "child_error.json", failure(error))
        raise


def failure(error):
    frame = error.__traceback__
    while frame.tb_next:
        frame = frame.tb_next
    return {
        "utc": stamp(), "reason": str(error) if isinstance(error, SystemExit) else None,
        "error": type(error).__name__, "module": Path(frame.tb_frame.f_code.co_filename).name,
        "function": frame.tb_frame.f_code.co_name, "line": frame.tb_lineno,
    }


def runtime(stage):
    pins = SPEC["sources"]
    registry = Path(pins["historical_registry"])
    plan.verify({str(registry): pins["historical_registry_sha256"]})
    inherited = source.read(registry)["files"]
    plan.verify({p: v for p, v in inherited.items() if p.startswith("scripts/") and p.endswith(".py")
                 and (p.startswith("scripts/decode_live_asr") or Path(p).stem in (
                     "guard_spoken_reasoning", "synthesis_focus_slot", "synthesis_focus_guard",
                     "spoken_reasoning", "decode_note_process_study",
                 ))})
    if stage == "build":
        return [], {}
    from . import pilot

    plan.verify({p: v for p, v in inherited.items() if p.startswith("src/")})
    return pilot.runtime()


def budget(rows, block):
    if not rows:
        return 200
    return 37 + sum(r["samples"] / SPEC["design"]["rate"] + 3 for r in rows if block < 0 or r["block"] == block)


def execute(stage):
    order = schedule(stage)
    predecessor = dependency(stage)
    bounds = plan.slot(stage)
    if any(record(stage, suffix).exists() for suffix in ("attempt", "failure", "valid", None)):
        raise FileExistsError("Earlier attempt preserved")
    work(stage).mkdir(mode=0o700, parents=True)
    files = plan.code()
    attempt = {
        "stage": stage, "slot": bounds, "pid": os.getpid(), "utc": stamp(),
        "protocol": source.digest(PLAN), "files": files, "predecessor": predecessor, "order": order,
    }
    source.freeze(record(stage, "attempt"), attempt)
    logs, batches = [], []
    guard = None
    try:
        guard = plan.Preflight(False)
        guard.start()

        def check():
            guard.require()
            limits.check(guard.record(), preflight=True)

        rows, totals = limits.watched(lambda: runtime(stage), check)
        budgets = [budget(rows, b) for b, _ in order]
        seal = {
            "stage": stage, "utc": stamp(), "slot": bounds, "preflight": guard.record(),
            "attempt": source.digest(record(stage, "attempt")), "panel": totals, "worker_budgets_s": budgets,
        }
        source.freeze(work(stage) / "seal.json", seal)
        guard = guard.active()
        for index, (block, arm) in enumerate(order):
            if guard.remaining < sum(budgets[index:]) + SPEC["design"]["reserve_s"]:
                raise SystemExit("Insufficient time for remaining workers")
            prior = guard.record()
            dest = work(stage) / f"{block}_{arm}.json"
            source.freeze(dest.with_suffix(".start.json"), {"utc": stamp(), "block": block, "arm": arm})
            log = resources.supervise(guard, dest, stage, block, arm)
            logs.append(log)
            source.freeze(dest.with_suffix(".guard.json"), log)
            if log["stop"] or log["status"]:
                raise SystemExit("Worker interrupted " + str(log["stop"] or log["status"]))
            raw = resources.validate(guard, log, dest, prior, index + 1)
            if stage == "build":
                if raw["inference"] or raw["peak"] + raw["child_peak"] + log["supervisor_bytes"] >= guard.cap:
                    raise ValueError("Exceeded build bounds")
            else:
                from . import pilot

                pilot.validate(raw, dest, block, arm)
            batches.append(raw)
            print("retained", block, arm, log["wall_s"], log["peak_mib"], flush=True)

        def reconcile():
            if files != plan.code() or predecessor != dependency(stage) or runtime(stage)[1] != totals:
                raise ValueError("Changed study inputs")
            if stage == "build":
                result = batches[0]
            else:
                from . import analysis

                noise = source.read(record("pilot"))["data"]["aa"]["absolute_p95_gap_ms"] if stage == "paired" else None
                result = analysis.comparison(stage, rows, batches, logs, noise)
            source.freeze(record(stage), seal | {"logs": logs, "data": result})
            if result != source.read(record(stage))["data"]:
                raise ValueError("Inconsistent report")

        limits.watched(reconcile, lambda: guard.checkpoint(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        limits.check_final(logs[-1]["resource"], guard.record())
        plan.slot(stage)
        complete = {
            "utc": stamp(), "stage": stage, "attempt": seal["attempt"],
            "result": source.digest(record(stage)), "guard": guard.record(),
        }
        source.freeze(record(stage, "valid"), complete)
        print("verified", stage, complete["result"], flush=True)
    except BaseException as error:
        info = failure(error) | {
            "attempt": source.digest(record(stage, "attempt")), "stage": stage, "logs": logs,
            "guard": guard.record() if guard else {}, "decision": None,
            "observations": {p.name: len(p.read_text().splitlines()) for p in work(stage).glob("*.jsonl")},
        }
        details = work(stage) / "child_error.json"
        if details.exists():
            info["child"] = source.read(details)
        source.freeze(record(stage, "failure"), info)
        raise


def main():
    sys.addaudithook(plan.exclude)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=plan.STAGES)
    parser.add_argument("block", type=int, nargs="?")
    parser.add_argument("arm", nargs="?")
    args = parser.parse_args()
    plan.slot(args.stage)
    if (
        not sys.dont_write_bytecode or os.getpriority(os.PRIO_PROCESS, 0) != 19
        or Path.home() != HOME.resolve(strict=True)
        or (Path(os.environ["HF_HOME"]) / "hub").resolve(strict=True)
        != (HOME / ".cache/huggingface/hub").resolve(strict=True)
    ):
        raise SystemExit("Expected the isolated offline command")
    with patch.object(limits, "GUARD", plan.GUARD), patch.object(resources, "MODULE", plan.MODULE):
        if args.block is not None:
            child(args.stage, args.block, args.arm)
            return
        signal.signal(signal.SIGTERM, interrupt)
        with (ROOT.parent.parent / "implementation.json").open() as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(args.stage)


if __name__ == "__main__":
    main()
