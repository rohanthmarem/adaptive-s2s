from __future__ import annotations

import argparse
import base64
import fcntl
import json
import os
import resource
import signal
from datetime import UTC, datetime
from importlib.metadata import distribution, version
from pathlib import Path
from unittest.mock import patch

from . import design as d
from . import prepare
from .design import KEY, ORDER, PRIVATE, ROOT, SPEC, limits, source

MODULE = "decode_live_asr_gamma.empty.run"


def timestamp():
    return datetime.now(UTC).isoformat()


def result_path(cohort, action):
    return ROOT / cohort / f"{action}.json"


def check_prior(cohort, action):
    result = result_path(cohort, action)
    private = PRIVATE / cohort / action
    finish = source.read(private / "finish.json")
    if (private / "failure.json").exists() or finish["result"] != source.digest(result):
        raise ValueError("Unverified prior phase")
    data = source.read(result)
    if data["registration"] != source.digest(d.REGISTRATION):
        raise ValueError("Prior phase used other code")
    return data


def validate_runtime(action):
    import decode_live_asr_panel as panel

    panel.assets.verify()
    for name, pin in SPEC["packages"].items():
        if version(name) != pin:
            raise ValueError("Changed environment " + name)
    for name, pin in SPEC["vad"].items():
        path = distribution("faster-whisper").locate_file("faster_whisper/" + name)
        if source.digest(path) != base64.urlsafe_b64decode(pin + "=").hex():
            raise ValueError("Changed VAD assets")
    graph = source.read(ROOT.parent / "exposure.json")["paths"]
    for path in (
        "out/encoder_v6/gamma232/ticks.onnx", "out/encoder_v6/gamma232/readout.pt",
        "out/encoder_v6/alignment/fit_gamma232/ami.npz",
    ):
        if source.digest(Path(path)) != graph[path]:
            raise ValueError("Changed timing model")
    if action == "fallback":
        if not check_prior("slurp", "native")["comparison"]["decision"]["qualifies"]:
            raise ValueError("Primary study did not qualify")
        cached = Path(os.environ["HF_HOME"]) / "hub/models--Systran--faster-whisper-base.en/snapshots"
        revision = source.read(ROOT.parent.parent / "inputs.json")["whisper"]["revision"]
        weights = source.read(ROOT.parent / "recovery/implementation.json")["whisper"]
        if any(source.digest(cached / revision / name) != sha for name, sha in weights.items()):
            raise ValueError("Changed Whisper revision")


def inputs(cohort, action):
    if action == "prepare":
        return [], {}
    prior = check_prior(cohort, "prepare")["prepared"]
    if action == "fallback":
        check_prior(cohort, "native")
    path = PRIVATE / cohort / "prepare/panel.json"
    if prior["panel_sha256"] != source.digest(path):
        raise ValueError("Changed prepared data")
    rows, totals = prepare.panel(cohort)
    if any(prior[k] != v for k, v in totals.items()):
        raise ValueError("Inconsistent preparation totals")
    validate_runtime(action)
    return rows, totals | {"panel_sha256": prior["panel_sha256"]}


def child(block, arm):
    action, cohort = [os.environ[KEY + k] for k in ("ACTION", "COHORT")]
    slot = d.slot(action, cohort)
    home = PRIVATE / cohort / action
    destination = home / f"{block}_{arm}.json"
    if (
        os.environ[KEY + "PARENT"] != str(os.getppid()) or os.getpgrp() != os.getpid()
        or os.environ[KEY + "RESULT"] != str(destination) or destination.exists()
        or (home / "failure.json").exists() or (home / "finish.json").exists()
        or not (home / f"{block}_{arm}.start.json").is_file()
        or (block, arm) not in (((-1, "prepare"),) if action == "prepare" else ORDER)
        or os.getpriority(os.PRIO_PROCESS, 0) != 19
        or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.environ.get("MOONSHINE_ORT_SINGLE_THREAD") is not None
        or any(os.environ.get(key) != "1" for key in (
            "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "RAYON_NUM_THREADS",
        ))
    ):
        raise SystemExit("Expected an isolated child")
    seal = source.read(home / "seal.json")
    if seal["slot"] != slot or seal["registration"] != d.check():
        raise SystemExit("Changed launch")
    try:
        if action == "prepare":
            data = prepare.worker(cohort)
        else:
            from . import pilot

            data = pilot.worker(cohort, action, block, arm, destination)
        source.freeze(destination, data)
    except BaseException as exc:
        code = exc.__traceback__
        while code.tb_next:
            code = code.tb_next
        source.freeze(home / "child_error.json", {
            "kind": type(exc).__name__, "function": code.tb_frame.f_code.co_name,
            "module": Path(code.tb_frame.f_code.co_filename).name, "line": code.tb_lineno,
        })
        raise


def validate_worker(guard, home, action, block, arm, log, before, number):
    from ..efficient import design, report

    limits.check_sequence(before, log["resource"], number)
    with patch.object(design, "GUARD", limits.live_limits(design.GUARD)):
        report.check_run(log)
    path = home / f"{block}_{arm}.json"
    raw = source.read(path)
    peak = report.peak_mib(log, raw["peak"])
    if peak * limits.MIB >= guard.cap:
        raise SystemExit("High-water memory cap")
    log.update(peak_mib=peak, worker_sha256=source.digest(path))
    if action != "prepare":
        journal = path.with_suffix(".jsonl")
        if (
            source.digest(journal) != raw["journal"] or raw["rows"] != [
                json.loads(line) for line in journal.read_text().splitlines()
            ]
            or raw["runtime"] != SPEC["runtime"]
        ):
            raise ValueError("Changed worker observations or runtime")
    return raw


def execute(action, cohort):
    slot = d.slot(action, cohort)
    from ..efficient import design, run

    design.home()
    path = result_path(cohort, action)
    stamp = d.check()
    if path.exists():
        raise FileExistsError("Prior result retained")
    home = PRIVATE / cohort / action
    home.mkdir(mode=0o700, parents=True, exist_ok=False)
    source.freeze(home / "attempt.json", {"utc": timestamp(), "slot": slot, "registration": stamp})
    os.environ[KEY + "ACTION"] = action
    os.environ[KEY + "COHORT"] = cohort
    guard = None
    logs, batches = [], []
    preparing = action == "prepare"
    try:
        guard = run.Guard()
        guard.start()

        def check_preflight():
            guard.require()
            limits.check(guard.record(), preflight=True)
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= (400 if preparing else 2016) * limits.MIB:
                raise SystemExit("Preflight exceeded memory budget")

        rows, totals = limits.watched(lambda: inputs(cohort, action), check_preflight)
        cases = ((-1, "prepare"),) if preparing else ORDER
        budgets = [
            60 if preparing else d.worker_budget([r for r in rows if r["block"] == i], action)
            for i, _ in cases
        ]
        seal = {
            "registration": stamp, "cohort": cohort, "action": action, "slot": slot,
            "preflight_utc": timestamp(), "preflight": guard.record(), "panel": totals, "budgets": budgets,
        }
        source.freeze(home / "seal.json", seal)
        guard = d.Guard(guard, run.counters, preparing)
        for index, (block, arm) in enumerate(cases):
            if guard.remaining < sum(budgets[index:]) + 20:
                raise SystemExit("Insufficient time for remaining pairs")
            prior = guard.record()
            output = home / f"{block}_{arm}.json"
            source.freeze(output.with_suffix(".start.json"), {"utc": timestamp(), "block": block, "arm": arm})
            with patch.object(run, "MODULE", MODULE):
                log = run.supervise(guard, output, block, arm)
            logs.append(log)
            source.freeze(output.with_suffix(".guard.json"), log)
            if log["status"] or log["stop"]:
                raise SystemExit("Worker interrupted " + str(log["stop"] or log["status"]))
            raw = validate_worker(guard, home, action, block, arm, log, prior, index + 1)
            batches.append(raw)
            print("retained", cohort, action, block, arm, round(log["elapsed_s"], 3), log["peak_mib"], flush=True)

        def reconcile():
            if d.check() != stamp or inputs(cohort, action)[1] != totals:
                raise ValueError("Inputs changed during execution")
            if preparing:
                _, counts = prepare.panel(cohort)
                prepared = batches[0]
                if (
                    any(prepared[k] != value for k, value in counts.items())
                    or prepared["panel_sha256"] != source.digest(home / "panel.json")
                    or prepared["payload_bytes"] > SPEC["payload_bytes"][cohort]
                ):
                    raise ValueError("Inconsistent preparation")
                result = {"prepared": prepared}
            else:
                from . import analysis

                result = {"comparison": analysis.collect(rows, batches, action, cohort)}
            return seal | {"runs": logs} | result

        result = limits.watched(reconcile, lambda: guard.checkpoint(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        limits.check_final(logs[-1]["resource"], guard.record())
        source.freeze(path, result)
        guard.checkpoint()
        source.freeze(home / "finish.json", {
            "utc": timestamp(), "result": source.digest(path), "guard": guard.record(),
        })
        if check_prior(cohort, action) != result:
            raise ValueError("Result serialization changed")
        print("verified", action, cohort, source.digest(path), result.get("comparison", {}).get("decision"))
    except BaseException as exc:
        failure = {
            "utc": timestamp(), "registration": stamp, "action": action, "cohort": cohort, "slot": slot,
            "exception": type(exc).__name__, "reason": str(exc), "runs": logs,
            "guard": guard.record() if guard is not None else {},
            "journal_rows": {
                p.name: sum(1 for _ in p.open()) for p in home.glob("[01]_*.jsonl")
            },
        }
        for name in ("child_error", "coverage"):
            detail = home / (name + ".json")
            if detail.is_file():
                failure[name] = source.read(detail)
        requests = home / "requests.jsonl"
        if requests.is_file():
            failure["payload_reserved"] = sum(json.loads(line)["bytes"] for line in requests.read_text().splitlines())
        source.freeze(home / "failure.json", failure)
        source.freeze(path.with_suffix(".failure.json"), failure)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=(*d.ACTIONS, "worker"))
    parser.add_argument("cohort")
    parser.add_argument("arm", nargs="?")
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if args.action == "worker":
        child(int(args.cohort), args.arm)
        return
    d.slot(args.action, args.cohort)
    from ..efficient import run

    signal.signal(signal.SIGTERM, run.study.stop)
    with run.panel.SEAL.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.action, args.cohort)


if __name__ == "__main__":
    main()
