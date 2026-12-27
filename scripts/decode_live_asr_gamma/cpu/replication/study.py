from __future__ import annotations

import argparse
import fcntl
import math
import os
import resource
import signal
import subprocess
import sys
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import decode_live_asr_panel as panel
import decode_live_asr_study as first
from spoken_reasoning import digest, encode, write_json

from ... import study
from .. import capture, report, run
from .. import design as d
from ..guarded import run as initial

ROOT = d.ROOT / "replication"
PLAN = ROOT / "protocol.json"
SPEC = panel.read(PLAN)
SEAL = ROOT / "implementation.json"
START, END = map(datetime.fromisoformat, SPEC["slot"])
LAUNCH = SPEC["change"]["launch_file_backed_gib"]
LIVE = SPEC["change"]["running_file_backed_gib"]
ABORT = d.path(0, "control").with_suffix(".interrupted.json")
FIRST_RESULT = d.RESULT
PREFLIGHT = ROOT / "preflight.json"
FAILURE = ROOT / "failure.json"


def registration():
    files = {"pilot": d.SEAL, "guard": initial.SEAL, "abort": ABORT, "observations": initial.JOURNAL}
    if {k: digest(path) for k, path in files.items()} != SPEC["prior"]:
        raise ValueError("Changed interrupted trial")
    if (
        initial.registration() != panel.read(initial.SEAL)
        or FIRST_RESULT.exists()
        or any(d.path(*case).exists() for case in d.cases())
    ):
        raise ValueError("Changed first attempt or completed scores")
    paths = [
        PLAN,
        Path("scripts/decode_live_asr_gamma/cpu/replication/study.py"),
        *Path("tests/test_decode_live_asr_gamma/cpu/replication").glob("test_*.py"),
    ]
    return {
        "prior": SPEC["prior"],
        "inputs": {str(p): digest(p) for p in paths},
        "guard": initial.LIMITS | SPEC["change"],
        "zero_new_swapouts": True,
    }


@contextmanager
def replication():
    saved = d.START, d.END, d.ROOT, d.RESULT, initial.SPEC
    d.START, d.END, d.ROOT, d.RESULT = START, END, ROOT, ROOT / "development.json"
    initial.SPEC = initial.SPEC | {"add": initial.SPEC["add"] | {"file_backed_gib": LIVE}}
    try:
        with initial.adjusted():
            yield
    finally:
        d.START, d.END, d.ROOT, d.RESULT, initial.SPEC = saved


class Guard(initial.Guard):
    def require(self):
        super().require()
        current, _ = initial.counters(self.slot.memory.stats)
        if current < LAUNCH or (not self.ready and self.backed < LAUNCH):
            raise SystemExit("Insufficient file-backed launch headroom")
        self.launch = current

    def record(self):
        return super().record() | {"launch_file_backed_gib": self.launch}


def authorize():
    d.authorize()
    home = Path(initial.SPEC["home"]).resolve(strict=True)
    if (
        Path.home() != home
        or panel.assets.CACHE.resolve(strict=True)
        != Path("out/decode/live_asr_pinned_55b601ea").resolve(strict=True)
        or (Path(os.environ["HF_HOME"]) / "hub").resolve(strict=True)
        != (home / ".cache/huggingface/hub").resolve(strict=True)
    ):
        raise SystemExit("Wrong replication model home")


def supervise(block, arm, guard, path):
    env = run.environment(arm, path)
    command = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "decode_live_asr_gamma.cpu.replication.study",
        "worker",
        str(block),
        arm,
    ]
    tree = first.Tree()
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
            parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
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
        "supervisor_bytes": parent,
        **tree.values(),
        "min_available_gib": guard.slot.minimum_gb,
        "min_swap_free_mib": guard.slot.minimum_swap_mib,
        "pressure": guard.max_level,
        "swap_growth_mib": guard.growth,
        "resource": guard.record(),
    }
    print(encode(log), flush=True)
    return log


def batch(block, arm, guard):
    path = d.path(block, arm)
    marker = path.with_suffix(".interrupted.json")
    raw = path.with_suffix(".worker.json")
    if any(p.exists() for p in (path, marker, raw)):
        raise ValueError("No repeat worker")
    guard.require()
    rows = d.rows(block)
    if guard.remaining < sum(t["stop"] - t["start"] for t in rows) / panel.SR + len(rows) + 7:
        raise SystemExit("Insufficient time for another complete batch")
    write_json(marker, {"arm": arm, "block": block, "stop": "incomplete"})
    log = supervise(block, arm, guard, raw)
    write_json(marker, log)
    if log["stop"] or log["status"]:
        raise SystemExit("Preserving interrupted replication")
    data = panel.read(raw)
    data.update(guard=log, seal=digest(d.SEAL), fingerprint=panel.signature(data["rows"]))
    report.validate(data, block, arm)
    write_json(path, data)
    raw.unlink()
    marker.unlink()


def collect():
    preflight = panel.read(PREFLIGHT)
    if preflight["replication"] != digest(SEAL):
        raise ValueError("Changed replication preflight")
    result = report.collect()
    readings = [preflight["resource"] | {"batch": None}]
    for log in result["runs"]:
        readings.append(log["resource"] | {"batch": digest(d.path(log["block"], log["arm"]))})
    initial.validate(readings)
    if (
        min(r["launch_file_backed_gib"] for r in readings) < LAUNCH
        or readings[0]["min_file_backed_gib"] < LAUNCH
    ):
        raise ValueError("Unverified file-backed headroom at launch")
    return result | {
        "designation": SPEC["designation"],
        "interruption": panel.read(ABORT),
        "first_observations": panel.read(initial.JOURNAL),
        "exposure": SPEC["exposure"],
        "replication": digest(SEAL),
        "preflight": digest(PREFLIGHT),
    }


def verify():
    result = collect()
    if result != panel.read(d.RESULT):
        raise ValueError("Changed replicated results")
    print("Verified", digest(d.RESULT), result["gates"])


def execute():
    authorize()
    if d.RESULT.exists():
        return verify()
    if PREFLIGHT.exists() or FAILURE.exists() or (ROOT / "batches").exists():
        raise SystemExit("No rerun after interruption")
    guard = Guard()
    try:
        run_batches(guard)
    except BaseException as exc:
        data = guard.record() if hasattr(guard, "launch") else {}
        if hasattr(guard, "slot"):
            data.update(
                available_gib=guard.slot.minimum_gb,
                free_mib=guard.slot.minimum_swap_mib,
                min_file_backed_gib=guard.backed,
                initial_swapouts=guard.baseline,
                swapouts=guard.outs,
                growth_mib=guard.growth,
                pressure=guard.max_level,
            )
        write_json(
            FAILURE,
            {
                "time": datetime.now(UTC).isoformat(),
                "replication": digest(SEAL),
                "exception": type(exc).__name__,
                "reason": str(exc) if isinstance(exc, SystemExit) else None,
                "observations": {
                    k: v for k, v in data.items() if not isinstance(v, float) or math.isfinite(v)
                },
                "completed": [str(d.path(*case)) for case in d.cases() if d.path(*case).is_file()],
            },
        )
        raise


def run_batches(guard):
    guard.start()
    preflight = {"resource": guard.record(), "replication": digest(SEAL)}
    panel.freeze(PREFLIGHT, preflight)
    print(encode(preflight), flush=True)
    for block, arm in d.cases():
        batch(block, arm, guard)
    panel.freeze(d.RESULT, collect())
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("seal", "run", "worker", "check", "inputs"))
    parser.add_argument("block", nargs="?", type=int, choices=(0, 1))
    parser.add_argument("arm", nargs="?", choices=d.ORDER)
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, initial.LIMITS["nice"])
    if args.action == "worker":
        with replication():
            authorize()
            capture.worker(args.block, args.arm)
    elif args.action == "seal":
        panel.freeze(SEAL, registration())
    elif registration() != panel.read(SEAL):
        raise ValueError("Changed replication registration")
    elif args.action == "inputs":
        print("Verified", digest(SEAL))
    else:
        with replication():
            if args.action == "check":
                verify()
            else:
                signal.signal(signal.SIGTERM, study.stop)
                with panel.SEAL.open() as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    execute()
