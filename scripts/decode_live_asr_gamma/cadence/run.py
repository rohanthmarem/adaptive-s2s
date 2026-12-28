from __future__ import annotations

import argparse
import base64
import fcntl
import json
import os
import resource
import signal
from importlib.metadata import distribution, version
from pathlib import Path

from . import plan
from .plan import HOME, ORDER, PREFIX, PRIVATE, ROOT, SPEC, limits, source, stamp


def whisper_path():
    return Path(os.environ["HF_HOME"]) / "hub/models--Systran--faster-whisper-base.en/snapshots" / SPEC["whisper_revision"]


def runtime(action):
    from ..empty.design import SPEC as prior

    if (
        Path.home() != HOME.resolve(strict=True)
        or (Path(os.environ["HF_HOME"]) / "hub").resolve(strict=True)
        != (HOME / ".cache/huggingface/hub").resolve(strict=True)
    ):
        raise ValueError("Expected isolated ASR home")
    packages = prior["packages"]
    if any(version(name) != packages[name] for name in ("numpy", "soundfile", "soxr")):
        raise ValueError("Changed input environment")
    if action == "prepare":
        return [], {}
    import decode_live_asr_assets as assets

    from ..efficient import native
    from . import cohort

    finish = source.read(PRIVATE / "prepare/finish.json")
    prepared = ROOT / "prepare.json"
    if (
        finish["result"] != source.digest(prepared) or (PRIVATE / "prepare/failure.json").exists()
        or source.read(prepared)["registration"] != source.digest(plan.LOCK)
    ):
        raise ValueError("Invalid preparation")
    rows, totals = cohort.load()
    data = source.read(prepared)["data"]
    if any(data[k] != v for k, v in totals.items()):
        raise ValueError("Changed panel")
    if assets.API.resolve(strict=True) != native.WHEEL.resolve(strict=True):
        raise ValueError("Unpinned API")
    assets.verify()
    if any(version(name) != ver for name, ver in packages.items()):
        raise ValueError("Changed package")
    for name, encoded in prior["vad"].items():
        path = distribution("faster-whisper").locate_file("faster_whisper/" + name)
        if source.digest(path) != base64.urlsafe_b64decode(encoded + "=").hex():
            raise ValueError("Changed VAD model")
    for name, expected in SPEC["whisper"].items():
        if source.digest(whisper_path() / name) != expected:
            raise ValueError("Changed Whisper asset")
    for name, expected in SPEC["timing"].items():
        if source.digest(Path(name)) != expected:
            raise ValueError("Changed gamma timing asset")
    return rows, totals


def child(action, block, arm):
    from guard_spoken_reasoning import THREAD_LIMITS

    slot = plan.slot(action)
    home = PRIVATE / action
    destination = home / f"{block}_{arm}.json"
    seal = source.read(home / "seal.json")
    if (
        os.getpgrp() != os.getpid() or os.environ.get(PREFIX + "PARENT") != str(os.getppid())
        or os.environ.get(PREFIX + "RESULT") != str(destination) or destination.exists()
        or (block, arm) not in (((-1, "prepare"),) if action == "prepare" else ORDER)
        or not destination.with_suffix(".start.json").exists()
        or any((home / f"{s}.json").exists() for s in ("finish", "failure"))
        or seal["slot"] != slot or seal["registration"] != plan.verify()
        or os.getpriority(os.PRIO_PROCESS, 0) != 19
        or any(os.environ.get(k) != "1" for k in THREAD_LIMITS)
        or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider"
        or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.environ.get("INKLING_SPEECH") != "onnx"
    ):
        raise SystemExit("Expected dedicated offline worker")
    try:
        if action == "prepare":
            from . import cohort

            data = cohort.worker()
        else:
            from . import worker

            data = worker.observe(destination, block, arm, whisper_path())
        source.freeze(destination, data)
    except BaseException as exc:
        frame = exc.__traceback__
        while frame.tb_next:
            frame = frame.tb_next
        source.freeze(home / "child_error.json", {
            "type": type(exc).__name__, "module": Path(frame.tb_frame.f_code.co_filename).name,
            "function": frame.tb_frame.f_code.co_name, "line": frame.tb_lineno,
        })
        raise


def budget(rows, block):
    if block == -1:
        return 50
    return 37 + sum(r["samples"] / plan.RATE + 3 for r in rows if r["block"] == block)


def validate_worker(raw, destination, block, arm):
    from ..empty.design import SPEC as prior

    if arm == "prepare":
        if raw["payload_bytes"] != 0:
            raise ValueError("Exceeded network cap")
        return
    journal = destination.with_suffix(".jsonl")
    if (
        raw["arm"] != arm or raw["block"] != block or raw["runtime"] != prior["runtime"]
        or raw["journal_sha256"] != source.digest(journal)
        or raw["primary"] != [json.loads(line) for line in journal.read_text().splitlines()]
    ):
        raise ValueError("Changed observations")


def execute(action):
    slot = plan.slot(action)
    from ..zero import resources

    resources.MODULE = "decode_live_asr_gamma.cadence.run"

    path = ROOT / f"{action}.json"
    work = PRIVATE / action
    lock = plan.verify()
    if path.exists() or path.with_suffix(".failure.json").exists():
        raise FileExistsError("Prior attempt preserved")
    work.mkdir(mode=0o700, parents=True, exist_ok=False)
    source.freeze(work / "attempt.json", {"utc": stamp(), "registration": lock, "slot": slot})
    logs, batches = [], []
    guard = None
    try:
        guard = resources.Preflight(action == "prepare")
        guard.start()

        def preflight():
            guard.require()
            limits.check(guard.record(), preflight=True)

        rows, totals = limits.watched(lambda: runtime(action), preflight)
        order = ((-1, "prepare"),) if action == "prepare" else ORDER
        budgets = [budget(rows, i) for i, _ in order]
        seal = {
            "registration": lock, "slot": slot, "action": action, "utc": stamp(), "preflight": guard.record(),
            "budgets": budgets, "panel": totals,
        }
        source.freeze(work / "seal.json", seal)
        guard = guard.active()
        for i, (block, arm) in enumerate(order):
            if guard.remaining < sum(budgets[i:]) + 20:
                raise SystemExit("Insufficient time for remaining pairs")
            prior = guard.record()
            dest = work / f"{block}_{arm}.json"
            source.freeze(dest.with_suffix(".start.json"), {"utc": stamp(), "block": block, "arm": arm})
            log = resources.supervise(guard, dest, action, block, arm)
            logs.append(log)
            source.freeze(dest.with_suffix(".guard.json"), log)
            if log["stop"] or log["status"]:
                raise SystemExit("Worker interrupted " + str(log["stop"] or log["status"]))
            data = resources.validate(guard, log, dest, prior, i + 1)
            validate_worker(data, dest, block, arm)
            batches.append(data)
            print("retained", block, arm, log["wall_s"], log["peak_mib"], flush=True)

        def reconcile():
            if plan.verify() != lock or runtime(action)[1] != totals:
                raise ValueError("Changed inputs during trial")
            if action == "prepare":
                from . import cohort

                result = batches[0]
                if any(result[k] != v for k, v in cohort.load()[1].items()):
                    raise ValueError("Inconsistent selection")
            else:
                from . import analysis

                result = analysis.compare(rows, batches, logs)
            source.freeze(path, seal | {"runs": logs, "data": result})
            if source.read(path)["data"] != result:
                raise ValueError("Unexpected serialized report")

        limits.watched(reconcile, lambda: guard.checkpoint(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        limits.check_final(logs[-1]["resource"], guard.record())
        finish = {"utc": stamp(), "result": source.digest(path), "guard": guard.record()}
        source.freeze(work / "finish.json", finish)
        source.freeze(path.with_suffix(".completion.json"), finish)
        print("verified", action, finish["result"], source.read(path)["data"].get("decision"))
    except BaseException as exc:
        failure = {
            "utc": stamp(), "registration": lock, "slot": slot, "action": action,
            "error": type(exc).__name__, "reason": str(exc), "runs": logs,
            "guard": guard.record() if guard is not None else {},
            "completed_rows": {p.name: len(p.read_text().splitlines()) for p in work.glob("[01]_*.jsonl")},
        }
        child_error = work / "child_error.json"
        if child_error.exists():
            failure["child"] = source.read(child_error)
        if action == "prepare":
            failure["eligible"] = {
                key: source.read(work / (key + ".json")) for key in plan.STUDY["partitions"]
                if (work / (key + ".json")).is_file()
            }
        source.freeze(work / "failure.json", failure)
        source.freeze(path.with_suffix(".failure.json"), failure)
        raise


def interrupt(signum, frame):
    raise SystemExit("Interrupted")


def main():
    plan.isolate()
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["register", "prepare", "paired"])
    parser.add_argument("block", nargs="?", type=int)
    parser.add_argument("arm", nargs="?")
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if args.action == "register":
        plan.slot("synthetic")
        plan.register()
        print(plan.verify())
        return
    if args.block is not None:
        child(args.action, args.block, args.arm)
        return
    plan.slot(args.action)
    signal.signal(signal.SIGTERM, interrupt)
    with (ROOT.parent.parent / "implementation.json").open() as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.action)


if __name__ == "__main__":
    main()
