from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
import signal
import sys
import threading
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from decode_release_guard import competing
from guard_spoken_reasoning import preflight
from local_gpu import local_server
from reasoning_direct_digest import verified_paths
from reasoning_direct_fifo import FramedLink, frame
from reasoning_direct_forward import AUDIT_SHA256, PREFIX, verified_suffix, verify_prefix
from reasoning_direct_headroom import Headroom
from reasoning_direct_native import BINARY_SHA, MIN_RESERVE, Monitor, execute_one, isolated, packet, stable
from reasoning_direct_records import Journal, context, predictions
from reasoning_direct_resume import AUTHORIZATION as PREVIOUS, projection
from reasoning_direct_runtime import MIN_START_SECONDS
from reasoning_direct_store import (
    ROOT, Study, committed, digest, file_hash, parse, read, require, save, timestamp,
)

AUTHORIZATION = "dev_framed_0055"
START = datetime(2026, 12, 28, 0, 55, 10, tzinfo=UTC)
END = datetime(2026, 12, 28, 1, 10, 45, tzinfo=UTC)
RESULT = "e3e24ae8ca2e1d3a22e7fb02dcd76eddbaf16b475d9824175bcc186d343a07d3"
TEARDOWN_S = 12


def window(now, until):
    require(START <= now < until == END, "Outside framed development window")


@contextmanager
def hard_stop(until):
    def abort(*_):
        raise SystemExit("Reserved native teardown")

    duration = until.timestamp() - time.time() - TEARDOWN_S
    require(duration > 0, "Insufficient time for teardown")
    previous = signal.signal(signal.SIGUSR1, abort)
    alarm = threading.Timer(duration, os.kill, args=(os.getpid(), signal.SIGUSR1))
    alarm.daemon = True
    alarm.start()
    try:
        yield
    finally:
        alarm.cancel()
        alarm.join()
        signal.signal(signal.SIGUSR1, previous)


def wire_proof(rows):
    require(len(rows) == 96, "Wrong number of TML records")
    encoded = []
    for index, row in enumerate(rows):
        require(row["index"] == index and row["length"] == len(row["ids"]), "Changed TML shape")
        expected = [index, int(row["mode"] == "direct"), row["prefix"], row["length"], *row["ids"]]
        message = packet(row)
        sizes = []
        for sent, width in ((1, 4095), (4096, 4092)):
            wire = frame(message, sent)
            require(len(wire) == width and wire == message.ljust(width)
                    and list(map(int, wire.split())) == expected, "Framing changed TML or request fields")
            sizes.append(len(wire))
        encoded.append([expected, sizes])
    return {"rows": len(encoded), "comparisons": 2 * len(encoded), "sha256": digest(encoded)}


def registration(study):
    path = study.public(AUTHORIZATION)
    result = study.public("fifo_result")
    probe = study.public("fifo_probe")
    design = study.public("dev_digest_design")
    audit = study.public(PREVIOUS + "_audit")
    for target in (path, result, probe, audit, design, study.public("dev_runtime")):
        committed(target)
    rules = read(path)
    require(rules["phase"] == "dev" and datetime.fromisoformat(rules["start_utc"]) == START
            and datetime.fromisoformat(rules["end_utc"]) == END and rules["indices"] == [2, 96]
            and rules["teardown_s"] == TEARDOWN_S and file_hash(audit) == rules["audit_sha256"] == AUDIT_SHA256
            and file_hash(result) == rules["result_sha256"] == RESULT
            and file_hash(design) == rules["digest_design_sha256"]
            and file_hash(probe) == read(result)["registration_sha256"]
            and file_hash(study.public("dev_runtime")) == rules["runtime_sha256"] == read(audit)["runtime_sha256"],
            "Invalid framed development registration")
    sources = read(probe)["sources"]
    for name in ("scripts/reasoning_direct_fifo.py", "scripts/reasoning_direct_forward.py",
                 "scripts/reasoning_direct_digest.py", "tests/test_reasoning_direct_digest.py",
                 "scripts/reasoning_direct_framed.py", "tests/test_reasoning_direct_framed.py"):
        source = ROOT / name
        committed(source)
        require(file_hash(source) == rules["sources"][name] == sources.get(name, rules["sources"][name]),
                "Unpinned adapter or runner")
    return file_hash(path), rules["runtime_sha256"]


def run(study, journal, indices, end, headroom, pin):
    rows = journal.rows
    require(indices == range(2, 96) and journal.replay() == PREFIX, "Only 94 unsent rows are authorized")
    proof = wire_proof(rows)
    print(json.dumps({"preflight": "development", "wire": proof}), flush=True)
    index = indices.start
    require(end - time.monotonic() >= MIN_START_SECONDS, "Insufficient window for initialization")
    preflight()
    require(not competing(), "Conflicting model process")
    watch = Monitor(end, headroom)
    log = watch.record
    log.update(start_index=index, phase="dev", context=journal.context_id, binary_sha256=BINARY_SHA,
               runtime_sha256=pin, wire=proof)
    try:
        paths = verified_paths(watch)
        require(end - time.monotonic() >= MIN_START_SECONDS, "Insufficient window after verification")
        while index < len(rows) and end - time.monotonic() > MIN_RESERVE + 10:
            if headroom is not None and headroom.children:
                stable(watch)
            watch.check(launching=True)
            if headroom is not None:
                require(not log["max_swap_growth_mib"], "Unstable swap before process start")
            with ExitStack() as stack:
                link = FramedLink(stack, study.root)
                start = time.monotonic()
                proc = stack.enter_context(local_server(isolated(paths, link), Path(os.devnull)))
                if headroom is not None:
                    headroom.children.append(proc)
                    headroom.last = None
                link.stop = proc.kill

                def check():
                    watch.check(proc)

                link.startup(check, min(45, end - start - MIN_RESERVE))
                log["startup_s"].append(time.monotonic() - start)
                while index < len(rows) and end - time.monotonic() > MIN_RESERVE:
                    check()
                    require(index in indices and rows[index]["index"] == index, "Excess or reordered request")
                    if end - time.monotonic() <= MIN_RESERVE:
                        break
                    keep = execute_one(journal, rows[index], link, check)
                    index += 1
                    if not keep:
                        proc.kill()
                        break
        log["ok"] = index == len(rows)
    finally:
        if headroom is not None:
            headroom.finish(log)
        log.update(end=timestamp(), stop_index=index, requests=len(rows))
        with (study.root / "native_runs.jsonl").open("a") as stream:
            print(json.dumps(log), file=stream)
        print(json.dumps(log), flush=True)


def launch(study, until):
    window(datetime.now(UTC), until)
    headroom = None
    try:
        with (study.root / "study.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            authorization, pin = registration(study)
            require(not logged(study, authorization), "Window already attempted")
            journal, indices = verified_suffix(study)
            headroom = Headroom(authorization)
            end = time.monotonic() + until.timestamp() - time.time() - TEARDOWN_S
            run(study, journal, indices, end, headroom, pin)
    finally:
        if headroom is not None:
            headroom.confirm_release(study)


def logged(study, authorization):
    with (study.root / "native_runs.jsonl").open() as stream:
        return [r for r in map(parse, stream) if r.get("authorization_sha256") == authorization]


def receipt(study, activate):
    authorization, pin = registration(study)
    _, identity = context(study, "dev")
    rows = study.load("dev_plan", ("dev_asr",))
    journal = Journal(study.root / "dev" / "rows", identity, rows)
    runs = logged(study, authorization)
    require(len(runs) == 1, "Need exactly one framed session")
    log = runs[0]
    require(log["start_index"] == 2 and log["context"] == identity and log["phase"] == "dev"
            and log["runtime_sha256"] == pin and log["wire"] == wire_proof(rows)
            and all(child["returncode"] is not None for child in log["children"]),
            "Missing proof or unreleased child")
    history = journal.replay(recover=not activate)
    verify_prefix(journal, read(study.public(PREVIOUS + "_audit")), history)
    outputs = projection(journal, history)
    complete = len(history) == 96
    require(complete == log["ok"] or (complete and history[-1]["status"] == "interrupted" and not log["ok"]),
            "Inconsistent terminal state")
    summary = {
        "ended_utc": log["end"], "context": identity, "authorization_sha256": authorization,
        "status": Counter(row["status"] for row in history), "attempts": len(history),
        "unsent": len(rows) - len(history), "predictions_sha256": digest(outputs),
        "activation_computed": False, "complete": complete, "run_sha256": digest(runs),
        "runs": [{k: v for k, v in log.items() if k != "children"} | {"reaped": len(log["children"])}],
    }
    path = study.public("dev_receipts" if complete else AUTHORIZATION + "_stop")
    if activate:
        require(complete, "Cannot activate incomplete predictions")
        committed(path)
        require(read(path) == summary and file_hash(study.local("dev_predictions")) == digest(outputs),
                "Receipt changed before activation")
        predictions(study, "dev")
    else:
        if complete:
            save(study.local("dev_predictions"), outputs)
        save(path, summary)
        print({k: v for k, v in summary.items() if k != "runs"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("launch", "receipt", "activate"))
    parser.add_argument("--phase", required=True, choices=("dev",))
    parser.add_argument("--until", required=True, type=datetime.fromisoformat)
    parser.add_argument("--dev-headroom", required=True, action="store_true")
    options = parser.parse_args()
    require(sys.platform == "darwin" and sys.flags.no_site and ROOT == ROOT.cwd()
            and options.until.tzinfo == UTC, "Use local Python -S with UTC deadline")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    study = Study()
    window(datetime.now(UTC), options.until)
    if options.stage == "launch":
        with hard_stop(options.until):
            launch(study, options.until)
    else:
        with (study.root / "study.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            receipt(study, options.stage == "activate")
