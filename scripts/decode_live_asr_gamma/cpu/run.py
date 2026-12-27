from __future__ import annotations

import argparse
import fcntl
import os
import resource
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import UTC, datetime
from time import perf_counter_ns

import decode_live_asr_panel as panel
import decode_live_asr_study as first
from spoken_reasoning import digest, encode, write_json

from .. import study
from . import capture, report
from . import design as d


def environment(arm, destination):
    env = first.environment() | {
        first.PREFIX + "PARENT": str(os.getpid()),
        first.PREFIX + "RESULT": str(destination),
        "PYTHONPATH": "src:scripts:.",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop(d.SINGLE, None)
    if d.ARMS[arm]["single"]:
        env[d.SINGLE] = "1"
    return env


def supervise(block, arm, destination, guard):
    env = environment(arm, destination)
    command = [sys.executable, "-B", "-u", "-m", "decode_live_asr_gamma.cpu.run", "worker", str(block), arm]
    tree = first.Tree()
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    begin = datetime.now(UTC)
    start = perf_counter_ns()
    env[first.PREFIX + "ORIGIN"] = str(start)
    child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        while True:
            try:
                child.wait(timeout=0.04)
            except subprocess.TimeoutExpired:
                try:
                    tree.update(child.pid)
                except OSError:
                    if child.poll() is None:
                        raise
            parent = max(parent, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            reason = guard.observe(tree.bound + parent)
            if reason or child.returncode is not None:
                break
    finally:
        if child.poll() is None or child.returncode:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=3)
    log = {
        "block": block,
        "arm": arm,
        "start": begin.isoformat(),
        "end": guard.end.isoformat(),
        "elapsed_s": (perf_counter_ns() - start) / 1e9,
        "status": child.returncode,
        "stop": reason,
        "min_available_gib": guard.slot.minimum_gb,
        "min_swap_free_mib": guard.slot.minimum_swap_mib,
        "pressure": guard.max_level,
        "swap_growth_mib": guard.growth,
        "supervisor_bytes": parent,
        **tree.values(),
    }
    print(encode(log), flush=True)
    return log


def batch(block, arm, guard):
    dest = d.path(block, arm)
    interrupted = dest.with_suffix(".interrupted.json")
    raw = dest.with_suffix(".worker.json")
    if interrupted.exists() or raw.exists():
        raise ValueError("No rerun after interruption")
    if dest.exists():
        report.validate(panel.read(dest), block, arm)
        return
    guard.require()
    rows = d.rows(block)
    if guard.remaining < sum(r["stop"] - r["start"] for r in rows) / panel.SR + len(rows) + 7:
        raise SystemExit("Too little time for a full block and endpoint allowance")
    write_json(interrupted, {"block": block, "arm": arm, "stop": "incomplete"})
    log = supervise(block, arm, raw, guard)
    write_json(interrupted, log)
    if log["stop"] or log["status"]:
        raise SystemExit("Interrupted CPU pilot")
    report_data = panel.read(raw)
    report_data.update(guard=log, fingerprint=panel.signature(report_data["rows"]), seal=digest(d.SEAL))
    report.validate(report_data, block, arm)
    write_json(dest, report_data)
    raw.unlink()
    interrupted.unlink()


def run():
    d.authorize()
    d.confirm()
    if d.RESULT.exists():
        return report.verify()
    guard = d.policy.Guard()
    guard.start()
    for block, arm in d.cases():
        batch(block, arm, guard)
    panel.freeze(d.RESULT, report.collect())
    report.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "check", "worker"))
    parser.add_argument("block", nargs="?", type=int, choices=(0, 1))
    parser.add_argument("arm", nargs="?", choices=d.ORDER)
    args = parser.parse_args()
    if args.action == "worker":
        d.authorize()
        capture.worker(args.block, args.arm)
    elif args.action == "check":
        d.confirm()
        report.verify()
    else:
        signal.signal(signal.SIGTERM, study.stop)
        os.setpriority(os.PRIO_PROCESS, 0, d.policy.LIMITS["nice"])
        with panel.SEAL.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run()
