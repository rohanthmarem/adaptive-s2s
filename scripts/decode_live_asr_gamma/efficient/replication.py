from __future__ import annotations

import argparse
import fcntl
import os
import signal
from datetime import UTC, datetime

from spoken_reasoning import digest, write_json

from .. import study
from ..cpu import capture
from . import design as d
from . import report, run, thread_count, wer

ROOT = d.ROOT / "replication"
LOCK = ROOT / "registration.json"
FIRST = d.SEAL
SEAL = ROOT / "implementation.json"
RESULT = ROOT / "development.json"
MODULE = "decode_live_asr_gamma.efficient.replication"


def batch(block, arm):
    return ROOT / "batches" / f"{block}_{arm}.json"


def confirm():
    spec = d.panel.read(LOCK)
    d.check_hashes(spec["paths"])
    initial = d.panel.read(FIRST)
    if (
        initial["sources"] != d.sources()
        or initial["protocol"] != digest(d.ROOT / "protocol.json")
        or spec["order"] != d.DESIGN["order"]
        or spec["guard"] != d.GUARD
        or (d.ROOT / "batches/0_pack.worker.json").exists()
        or (d.ROOT / "development.json").exists()
    ):
        raise ValueError("Original trial or frozen settings changed")
    return spec


def registration():
    spec = confirm()
    current = d.registration()
    old = d.panel.read(FIRST)
    if current["slot"] != spec["slot"] or any(
        current[key] != old[key] for key in ("sources", "build", "build_guard", "protocol")
    ):
        raise ValueError("Changed native assets, settings or authorized window")
    return current | {"replication": digest(LOCK)}


def launch(guard):
    guard.start()
    report.check_resource(guard.record(), preflight=True)
    registered = registration()
    guard.require()
    report.check_resource(guard.record(), preflight=True)
    report.check_run(registered["build_guard"]["guard"])
    if registered["build_guard"]["build"] != registered["build"]:
        raise ValueError("Changed native build before trial")
    if guard.remaining < sum(run.budget(i) for i, _ in d.cases()):
        raise SystemExit("Insufficient time for the paired study")
    d.panel.freeze(SEAL, registered | {"preflight": guard.record()})
    for block, arm in d.cases():
        if guard.remaining < run.budget(block):
            raise SystemExit("Insufficient time for another complete worker")
        run.launch(guard, batch(block, arm), block, arm)
    if registered != registration():
        raise ValueError("Registration changed during study")
    d.panel.freeze(RESULT, report.collect())
    report.verify()


def execute():
    d.slot()
    d.home()
    confirm()
    if any(p.exists() for p in (SEAL, RESULT, ROOT / "batches", ROOT / "failure.json")):
        raise FileExistsError("No further attempts")
    guard = run.Guard()
    try:
        launch(guard)
    except BaseException as exc:
        write_json(ROOT / "failure.json", {
            "time": datetime.now(UTC).isoformat(), "error": str(exc), "guard": guard.record(),
        })
        raise


def word_errors():
    targets = d.pilot.rows(0) + d.pilot.rows(1)
    initial = d.panel.read(d.pilot.SEAL)
    reference = d.pilot.gamma.result(d.pilot.gamma.DEV)
    files = d.panel.read(reference)["files"]
    if digest(reference) != initial["dependencies"][str(reference)]:
        raise ValueError("Changed development scores")
    matched = {}
    for block in (0, 1):
        path = d.pilot.gamma.receipt(d.pilot.gamma.DEV, block, d.pilot.BASE)
        if digest(path) != files[str(path)]:
            raise ValueError("Changed original word scores")
        for row in d.pilot.receipts.load(d.pilot.gamma.DEV, block, d.pilot.BASE)[1]:
            matched[row["id"]] = row
    if any(matched[r["id"]]["text_digest"] != r["text_digest"] for r in targets):
        raise ValueError("Unexpected AMI development transcripts")
    systems = {}
    for arm in d.SPEC["arms"]:
        rows = [row for i in (0, 1) for row in d.panel.read(batch(i, arm))["rows"]]
        systems[arm] = {
            key: wer.measure(report.pilot.subset(rows, key), matched) for key in ("all", "main", "brief")
        }
    return {"source": digest(reference), "development": digest(RESULT), "systems": systems}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "worker", "check", "inputs"))
    parser.add_argument("block", nargs="?", type=int)
    parser.add_argument("arm", nargs="?")
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, d.GUARD["nice"])
    if args.action == "worker":
        capture.threads = thread_count.threads
        run.child("worker", args.block, args.arm)
        return
    if args.action == "inputs":
        confirm()
        print("registered", digest(LOCK))
        return
    from unittest.mock import patch

    with (
        patch.object(d, "SEAL", SEAL), patch.object(d, "RESULT", RESULT), patch.object(d, "batch", batch),
        patch.object(run, "MODULE", MODULE),
    ):
        if args.action == "check":
            spec = confirm()
            actual = d.panel.read(SEAL)
            if actual["replication"] != digest(LOCK) or actual["slot"] != spec["slot"]:
                raise ValueError("Changed replication registration")
            report.verify()
            errors = word_errors()
            path = ROOT / "wer.json"
            if not path.exists():
                d.panel.freeze(path, errors)
            if d.panel.read(path) != errors:
                raise ValueError("Changed WER supplement")
            print("verified WER", digest(path))
        else:
            signal.signal(signal.SIGTERM, study.stop)
            with d.panel.SEAL.open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                execute()


if __name__ == "__main__":
    main()
