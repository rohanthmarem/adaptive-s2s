from __future__ import annotations

import argparse
import fcntl
import os
import resource
import signal
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from ... import design as d
from ... import report, run
from .. import analysis, source as s
from .. import study as original
from . import design as plan
from . import limits

MODULE = limits.SPEC["implementation"]["module"]
LIVE = limits.live_limits(d.GUARD)
RESERVE = limits.GUARD["reserve_s_after_workers"]
CUTOFF = LIVE["max_mib"] - LIVE["cutoff_margin_mib"]


def required_time():
    return limits.required_time(original.budget(i) for i, _ in original.cases())


def check_original(registered):
    previous = s.read(plan.PREVIOUS)
    if any(registered[k] != previous[k] for k in ("files", "build", "limits")):
        raise ValueError("Changed original inputs, binaries or preflight")


def registration():
    stamp = plan.check()
    plan.private_provenance()
    baseline = original.registration()
    check_original(baseline)
    return baseline | {
        "scope": limits.SPEC["scope"], "registration": stamp,
        "attempt": s.digest(plan.ATTEMPT), "live_limits": LIVE,
    }


@contextmanager
def trial():
    with (
        patch.object(d, "GUARD", LIVE), patch.object(d, "SEAL", plan.SEAL),
        patch.object(d.pilot, "rows", original.rows), patch.object(run, "MODULE", MODULE),
    ):
        yield


def worker(block, arm):
    limits.slot(*d.slot())
    if (block, arm) not in original.cases():
        raise SystemExit("Unexpected secondary worker")
    path = plan.batch(block, arm)
    seal = s.read(plan.SEAL)
    if (
        seal["registration"] != s.digest(plan.REGISTRATION) or seal["attempt"] != s.digest(plan.ATTEMPT)
        or os.environ.get(d.first.PREFIX + "RESULT") != str(path.with_suffix(".worker.json"))
        or not path.with_suffix(".interrupted.json").exists()
        or path.exists() or plan.FAILURE.exists() or plan.FINISH.exists()
    ):
        raise SystemExit("Expected a pending secondary worker")
    with patch.object(original, "SEAL", plan.SEAL), patch.object(original, "observations", plan.observations):
        original.worker(block, arm)


def verified_seal():
    seal = s.read(plan.SEAL)
    start, end = map(datetime.fromisoformat, seal["slot"])
    limits.slot(start, end)
    attempt = s.read(plan.ATTEMPT)
    started = datetime.fromisoformat(attempt["utc"])
    ready = datetime.fromisoformat(seal["preflight_end_utc"])
    proof = s.ROOT / "verified.json"
    check_original(seal)
    if (
        plan.FAILURE.exists()
        or not datetime.fromisoformat(s.read(plan.REGISTRATION)["utc"]) < start <= started < ready < end
        or (end - ready).total_seconds() < required_time()
        or seal["slot"] != attempt["slot"] or seal["attempt"] != s.digest(plan.ATTEMPT)
        or seal["registration"] != plan.check() or seal["registration"] != attempt["registration"]
        or seal["scope"] != limits.SPEC["scope"] or seal["live_limits"] != LIVE
        or seal["limits"] != d.GUARD or seal["files"] != (original.frozen() | {str(proof): s.digest(proof)})
    ):
        raise ValueError("Changed registration or unverified preflight")
    report.check_resource(seal["preflight"], preflight=True)
    limits.check(seal["preflight"], preflight=True)
    return seal


def sensitivity(rows, batches):
    pairs = [p for p in analysis.paired(rows, batches) if p["target"]["team"] not in plan.EXCLUDE]
    if plan.panel_counts([p["target"] for p in pairs]) != plan.panels()["sensitivity"]:
        raise ValueError("Changed sensitivity panel")
    return {
        "excluded_speakers": sorted(plan.EXCLUDE), "type": limits.SPEC["sensitivity"]["type"],
        "subsets": {
            k: analysis.comparison(items, k in analysis.INTERVAL_GROUPS)
            for k, items in analysis.groups(pairs).items()
        },
    }


def collect(private):
    seal = verified_seal()
    if private:
        plan.private_provenance()
    prior = seal["preflight"]
    previous = datetime.fromisoformat(seal["preflight_end_utc"])
    files = {}
    batches = []
    for number, (block, arm) in enumerate(original.cases(), 1):
        path = plan.batch(block, arm)
        data = s.read(path)
        log = data["guard"]
        current = log["resource"]
        with trial():
            report.check_batch(data, seal, block, arm)
        limits.check_sequence(prior, current, number)
        start = datetime.fromisoformat(log["start"])
        if start + timedelta(milliseconds=1) < previous or report.peak_mib(log, data["peak"]) >= CUTOFF:
            raise ValueError("Worker overlap or excessive memory")
        if private:
            with patch.object(original, "observations", plan.observations):
                original.confirm_raw(data, block, arm)
        prior = current
        previous = start + timedelta(seconds=log["elapsed_s"])
        files[str(path)] = s.digest(path)
        batches.append(data)
    if set(files) != {str(p) for p in (plan.ROOT / "batches").iterdir()}:
        raise ValueError("Incomplete or unexpected worker files")
    rows = s.read(plan.PANEL)["rows"]
    return {
        "scope": seal["scope"], "registration": seal["registration"], "seal": s.digest(plan.SEAL),
        "original_interruption": s.digest(plan.PRIOR), "files": files, "runs": [b["guard"] for b in batches],
        "cohorts": plan.panels(), **analysis.analyze(rows, batches), "sensitivity": sensitivity(rows, batches),
    }


def verify_finish(result):
    finish = s.read(plan.FINISH)
    last = result["runs"][-1]
    end = datetime.fromisoformat(last["start"]) + timedelta(seconds=last["elapsed_s"])
    done = datetime.fromisoformat(finish["utc"])
    remaining = (datetime.fromisoformat(last["deadline"]) - done).total_seconds()
    if finish["result"] != s.digest(plan.RESULT) or done < end or remaining < limits.GUARD["deadline_margin_s"]:
        raise ValueError("Invalid study completion")
    limits.check_final(last["resource"], finish["guard"])


def execute():
    slot = d.slot()
    limits.slot(*slot)
    d.home()
    plan.assert_empty()
    stamp = plan.check()
    s.freeze(plan.ATTEMPT, {
        "utc": datetime.now(UTC).isoformat(), "slot": [t.isoformat() for t in slot], "registration": stamp,
    })
    guard = None
    try:
        guard = run.Guard()
        guard.start()

        def preflight():
            guard.require()
            report.check_resource(guard.record(), preflight=True)
            limits.check(guard.record(), preflight=True)
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= CUTOFF * limits.MIB:
                raise SystemExit("Preflight memory cap")

        registered = limits.watched(registration, preflight)
        ready = datetime.now(UTC)
        if (guard.end - ready).total_seconds() < required_time():
            raise SystemExit("Insufficient slot for the complete secondary study")
        s.freeze(plan.SEAL, registered | {"preflight": guard.record(), "preflight_end_utc": ready.isoformat()})
        plan.PRIVATE.mkdir(mode=0o700, exist_ok=False)
        guard = limits.LiveGuard(guard, run.counters)
        for number, (block, arm) in enumerate(original.cases(), 1):
            if guard.remaining < original.budget(block) + RESERVE:
                raise SystemExit("Insufficient time for the next worker")
            path = plan.batch(block, arm)
            before = guard.record()
            with trial():
                run.launch(guard, path, block, arm)
            data = s.read(path)
            limits.check_sequence(before, data["guard"]["resource"], number)
            if report.peak_mib(data["guard"], data["peak"]) >= CUTOFF:
                raise SystemExit("Worker high-water mark reached the memory cutoff")

        def reconcile():
            if registration() != registered:
                raise ValueError("Changed secondary registration during study")
            s.freeze(plan.RESULT, collect(private=True))

        limits.watched(reconcile, lambda: guard.checkpoint(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        s.freeze(plan.FINISH, {
            "utc": datetime.now(UTC).isoformat(), "result": s.digest(plan.RESULT), "guard": guard.record(),
        })
        result = s.read(plan.RESULT)
        verify_finish(result)
        print("secondary", s.digest(plan.RESULT), result["decision"])
    except BaseException as exc:
        s.freeze(plan.FAILURE, {
            "utc": datetime.now(UTC).isoformat(), "error": type(exc).__name__, "reason": str(exc),
            "guard": guard.record() if guard is not None else {},
            "completed": [str(plan.batch(i, a)) for i, a in original.cases() if plan.batch(i, a).exists()],
        })
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "worker", "check", "private"))
    parser.add_argument("block", nargs="?", type=int)
    parser.add_argument("arm", nargs="?")
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, limits.GUARD["nice"])
    if args.action == "worker":
        worker(args.block, args.arm)
    elif args.action in ("check", "private"):
        result = collect(private=args.action == "private")
        if result != s.read(plan.RESULT):
            raise ValueError("Changed secondary comparison")
        verify_finish(result)
        print("verified secondary", s.digest(plan.RESULT))
    else:
        signal.signal(signal.SIGTERM, run.study.stop)
        with d.panel.SEAL.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute()


if __name__ == "__main__":
    main()
