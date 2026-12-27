from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
import sys
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from decode_release_guard import competing
from guard_spoken_reasoning import preflight
from local_gpu import local_server
from reasoning_direct_headroom import Headroom, verify_inputs
from reasoning_direct_native import (
    BINARY_SHA, MIN_RESERVE, Link, Monitor, execute_one, isolated, runtime, stable,
)
from reasoning_direct_resume import AUTHORIZATION, INTERRUPTED, inputs, verify_start, window
from reasoning_direct_store import ROOT, Study, committed, file_hash, read, require, timestamp

MIN_START_SECONDS = 295
SOURCES = (
    "build_decode_native", "decode_release_guard", "guard_spoken_reasoning", "inkling_decode", "local_gpu",
    "reasoning_direct_headroom", "reasoning_direct_native", "reasoning_direct_records",
    "reasoning_direct_runtime", "reasoning_direct_store", "spoken_reasoning", "synthesis_focus_guard",
    "synthesis_focus_slot", "v6_call_host",
)
JOURNAL = (
    "context", "first_marker_sha256", "first_receipt_sha256", "suffix_sha256", "remaining",
    "guard_sha256", "interruption_sha256",
)


def sources():
    return {name: file_hash(ROOT / "scripts" / (name + ".py")) for name in SOURCES}


def verify_pin(study, rules):
    path = study.public("dev_runtime")
    committed(path)
    pin = file_hash(path)
    require(rules.get("runtime_sha256") == pin, "A new development window must authorize this runtime")
    manifest = read(path)
    require(manifest["journal"] == {key: rules[key] for key in JOURNAL}, "Development journal changed")
    require(manifest["sources"] == sources(), "Native helper or guard changed")
    return pin


def verified_paths(watch):
    require(watch.headroom is not None and not watch.headroom.children, "Expected one development launch")
    require(hasattr(fcntl, "F_NOCACHE"), "macOS uncached GGUF verification required")
    watch.check(launching=True)
    require(not watch.record["max_swap_growth_mib"], "Unstable swap before verification")
    started = time.monotonic()
    paths = runtime()
    watch.record["verification_s"] = time.monotonic() - started
    stable(watch)
    return paths


def run(study, journal, end, headroom, pin):
    rows = journal.rows
    history = journal.replay()
    require(history == [INTERRUPTED] and len(rows) == 96, "Expected only the 95 unsent development requests")
    index = len(history)
    require(end - time.monotonic() >= MIN_START_SECONDS, "Insufficient window for initialization")
    preflight()
    require(not competing(), "Conflicting model process")
    watch = Monitor(end, headroom)
    log = watch.record
    log.update(start_index=index, phase="dev", context=journal.context_id, binary_sha256=BINARY_SHA,
               runtime_sha256=pin)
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
                link = Link(stack, study.root)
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
    window("dev", datetime.now(UTC), until)
    headroom = None
    try:
        with (study.root / "study.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            journal, rules = inputs(study, verify_inputs(study))
            verify_start(journal, rules)
            pin = verify_pin(study, rules)
            headroom = Headroom(file_hash(study.public(AUTHORIZATION)))
            run(study, journal, time.monotonic() + until.timestamp() - time.time(), headroom, pin)
    finally:
        if headroom is not None:
            headroom.confirm_release(study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("dev",))
    parser.add_argument("--until", required=True, type=datetime.fromisoformat)
    parser.add_argument("--dev-headroom", required=True, action="store_true")
    args = parser.parse_args()
    require(sys.platform == "darwin" and sys.flags.no_site and ROOT == ROOT.cwd(), "Use local Python -S")
    require(args.until.tzinfo == UTC, "Expected a UTC deadline")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    launch(Study(), args.until)
