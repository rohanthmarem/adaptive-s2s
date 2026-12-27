from __future__ import annotations

import argparse
import fcntl
import os
import resource
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import decode_live_asr_panel as panel
import decode_live_asr_study as first
from spoken_reasoning import encode, write_json

from . import design as d
from . import observe, receipts, report


def stop(signum, frame):
    raise SystemExit("Study interrupted")


def supervise(phase, block, arm, path, guard):
    env = first.environment() | {
        first.PREFIX + "PARENT": str(os.getpid()),
        first.PREFIX + "RESULT": str(path),
        "PYTHONPATH": "src:scripts:.",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if arm == "default":
        for key in first.THREAD_LIMITS:
            env.pop(key, None)
    tree = first.Tree()
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    reason = None
    begin = datetime.now(UTC)
    start = perf_counter_ns()
    env[first.PREFIX + "ORIGIN"] = str(start)
    child = subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", "decode_live_asr_gamma.study", "worker", phase, str(block), arm],
        env=env,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
    )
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
        "stage": phase,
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


def run_block(phase, block, arm, guard):
    dest = d.receipt(phase, block, arm)
    interrupted = dest.with_suffix(".interrupted.json")
    if interrupted.exists():
        raise ValueError("Preserving interrupted run")
    if dest.exists():
        receipts.load(phase, block, arm)
        return
    guard.require()
    paced = phase != d.DEV and arm in d.CLOCKS
    duration = sum((r["stop"] - r["start"]) / panel.SR for r in d.block_rows(phase, block)) if paced else 0
    if guard.remaining < max(15, duration + 3):
        raise SystemExit("Insufficient CPU slot for this block")
    write_json(interrupted, {"stage": phase, "block": block, "arm": arm, "stop": "incomplete"})
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "batch.json"
        log = supervise(phase, block, arm, path, guard)
        write_json(interrupted, log)
        if log["status"] or log["stop"]:
            raise SystemExit("Interrupted without retry")
        payload = panel.read(path)
    receipts.save(phase, block, arm, payload, log)
    interrupted.unlink()


def run(phase):
    guard = first.Guard()
    if d.result(phase).exists():
        report.display(report.verify(phase))
        return
    d.confirm()
    chosen = report.prior_choice(phase)
    cases = d.order(phase, chosen)
    d.inputs(phase)
    guard.start()
    if phase == d.EXTERNAL:
        d.hcrc.check_sources(guard.require)
    for block, arm in cases:
        run_block(phase, block, arm, guard)
    report.publish(phase, chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "worker"))
    parser.add_argument("stage", choices=d.PHASES)
    parser.add_argument("block", nargs="?", type=int, choices=(0, 1))
    parser.add_argument("arm", nargs="?", choices=d.ARMS)
    args = parser.parse_args()
    if args.action == "worker":
        observe.worker(args.stage, args.block, args.arm)
    else:
        first.slot_end()
        signal.signal(signal.SIGTERM, stop)
        os.setpriority(os.PRIO_PROCESS, 0, first.LIMITS["nice"])
        with panel.SEAL.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.stage)
