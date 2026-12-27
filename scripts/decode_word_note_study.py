from __future__ import annotations

import argparse
import fcntl
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import decode_word_note_panel as panel
from decode_note_process_study import Tree
from decode_note_study import ready
from guard_spoken_reasoning import environment
from spoken_reasoning import digest, encode, write_json
from synthesis_focus_slot import Slot

HERE = Path(__file__).resolve()
CPU = panel.SPEC["compute"]
PARENT = "DECODE_WORD_NOTE_PARENT"
START = "DECODE_WORD_NOTE_FROM"
END = "DECODE_WORD_NOTE_UNTIL"
STAGES = ("ami", "ivie")
MIB = 2**20


def window():
    start, end = (datetime.fromisoformat(os.environ[k]) for k in (START, END))
    if not start <= datetime.now(UTC) < end:
        raise SystemExit("Outside CPU slot")
    return end


def aggregate_only(value):
    if isinstance(value, dict):
        if set(value).intersection(
            {
                "text",
                "surface",
                "transcript",
                "audio",
                "segments",
                "tokens",
                "hypothesis",
                "word",
                "asr_text",
                "prob",
            }
        ):
            raise ValueError("Unexpected speech records")
        for entry in value.values():
            aggregate_only(entry)
    elif isinstance(value, list):
        for entry in value:
            aggregate_only(entry)
    elif isinstance(value, str) and not re.fullmatch(r"[a-f0-9]{64}|[bcdjlnp]-c[23]-[fm][1-9]_[1-9]", value):
        raise ValueError("Unexpected nonaggregate string")


def worker(stage):
    if os.environ.get(PARENT) != str(os.getppid()) or os.getpgrp() != os.getpid():
        raise SystemExit("Use guarded launcher")
    window()
    if (
        os.getpriority(os.PRIO_PROCESS, 0) < CPU["priority"]
        or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider"
    ):
        raise SystemExit("Unexpected CPU environment")
    if any(version(k) != v for k, v in panel.read(panel.SOURCES)["versions"].items()):
        raise SystemExit("Changed model environment")
    from decode_word_note_predict import run_ami, run_ivie

    result = {"ami": run_ami, "ivie": run_ivie}[stage]()
    aggregate_only(result)
    result["worker_peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(Path(os.environ["DECODE_WORD_NOTE_STATS"]), result)


def stop_reason(level, growth, low, peak, remaining):
    if level != CPU["pressure"] or growth > CPU["max_swap_growth_mib"] or low:
        return "memory_pressure"
    if peak >= (CPU["max_sum_rss_mib"] - 32) * MIB:
        return "combined_peak"
    if remaining < 3:
        return "deadline"
    return None


def supervise(stage, path, slot, sample, available, deadline):
    env = environment() | {
        PARENT: str(os.getpid()),
        "DECODE_WORD_NOTE_STATS": str(path),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "out/e2v_study/lib:src:scripts:out/encoder_v6/lib:.",
    }
    before = monotonic()
    log = {
        "stage": stage,
        "start": datetime.now(UTC).isoformat(),
        "latest": deadline.isoformat(),
        "available_gb": available,
    }
    low, growth, reason = sample.used, 0, None
    tree = Tree()
    child = subprocess.Popen(
        [sys.executable, "-B", "-u", HERE, "worker", stage],
        env=env,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        while True:
            try:
                child.wait(timeout=0.045)
            except subprocess.TimeoutExpired:
                try:
                    tree.update(child.pid)
                except OSError:
                    if child.poll() is None:
                        raise
            state = slot.sample()
            low = min(low, state.used)
            growth = max(growth, state.used - low)
            reason = stop_reason(
                state.pressure,
                growth,
                slot.check(state.free),
                tree.bound,
                (deadline - datetime.now(UTC)).total_seconds(),
            )
            if reason or child.returncode is not None:
                break
    finally:
        if child.poll() is None or child.returncode:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=2)
    log.update(
        status=child.returncode,
        stop=reason,
        elapsed_s=round(monotonic() - before, 4),
        min_swap_free_mib=slot.minimum_swap_mib,
        min_available_gb=slot.minimum_gb,
        swap_growth_mib=growth,
        **tree.values(),
    )
    print(encode(log), flush=True)
    if reason or child.returncode:
        write_json(panel.DIR / (stage + "_interrupted.json"), log)
        raise SystemExit("Interrupted stage")
    return log


def validate_guard(log, peak):
    if (
        log["stop"] is not None
        or log["status"] != 0
        or log["available_gb"] <= 10
        or log["min_swap_free_mib"] < 900
        or log["min_available_gb"] < 6.7
        or not 0 <= log["swap_growth_mib"] <= 8
        or not 0 < log["sum_rss_bytes"] == sum(log["rss_at_peak_bytes"])
        or not 0 < peak < CPU["max_sum_rss_mib"] * MIB
        or log["sum_rss_bytes"] >= CPU["max_sum_rss_mib"] * MIB
        or not 0 < log["sampled_peak_mib"] < CPU["max_sum_rss_mib"]
        or not 0
        < log["elapsed_s"]
        < (datetime.fromisoformat(log["latest"]) - datetime.fromisoformat(log["start"])).total_seconds()
    ):
        raise ValueError("Resource or time guard failed")


def run(stage):
    destination = panel.DIR / (stage + ".json")
    interrupted = destination.with_name(stage + "_interrupted.json")
    if destination.exists() or interrupted.exists():
        raise ValueError("Existing attempt")
    deadline = window()
    slot = Slot()
    initial, available = ready(slot)
    if (deadline - datetime.now(UTC)).total_seconds() < 65:
        raise SystemExit("Insufficient time")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "aggregate.json"
        write_json(
            interrupted, {"stage": stage, "start": datetime.now(UTC).isoformat(), "stop": "incomplete"}
        )
        log = supervise(stage, path, slot, initial, available, deadline)
        result = panel.read(path)
    aggregate_only(result)
    validate_guard(log, result["worker_peak_bytes"])
    write_json(
        destination,
        {
            "guard": log,
            "registration": digest(panel.SEAL),
            "result_sha256": panel.signature(result),
            "payload": result,
        },
    )
    interrupted.unlink()


def confirm():
    if panel.implementation() != panel.read(panel.SEAL) or panel.sources() != panel.read(panel.SOURCES):
        raise ValueError("Frozen study changed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "worker"))
    parser.add_argument("stages", nargs="+", choices=STAGES)
    args = parser.parse_args()
    if args.action == "worker":
        worker(*args.stages)
        return
    window()
    os.setpriority(os.PRIO_PROCESS, 0, CPU["priority"])
    with panel.SEAL.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in args.stages:
            confirm()
            run(stage)


if __name__ == "__main__":
    main()
