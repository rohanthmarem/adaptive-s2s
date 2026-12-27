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
from pathlib import Path
from time import monotonic, perf_counter_ns

import decode_live_asr_panel as panel
from decode_note_process_study import Tree
from guard_spoken_reasoning import THREAD_LIMITS, environment
from spoken_reasoning import digest, encode, sha, write_json
from synthesis_focus_slot import Slot

HERE = Path(__file__).resolve()
SPEC = panel.read(panel.PROTOCOL)
LIMITS = SPEC["compute"]
DEV, HELD = panel.SETS
PREFIX = "DECODE_LIVE_ASR_"
MIB = 2**20


def slot_end():
    start, end = [datetime.fromisoformat(os.environ[PREFIX + k]) for k in ("FROM", "UNTIL")]
    if not start <= datetime.now(UTC) < end:
        raise SystemExit("Outside approved CPU slot")
    return end


def order(stage, selected=None):
    if stage == HELD and selected not in ("compact", "moon", "feed"):
        raise ValueError("No eligible held candidate")
    return [
        (b, name)
        for b, arms in enumerate(SPEC["models"]["ordered_blocks"])
        for name in arms
        if stage == DEV or name in ("live", "default", selected)
    ]


def block_rows(stage, block):
    return panel.read(panel.DATA)["panels"][stage]["rows"][block::2]


def worker(stage, block, arm):
    if os.environ.get(PREFIX + "PARENT") != str(os.getppid()) or os.getpgrp() != os.getpid():
        raise SystemExit("Expected a guarded child")
    slot_end()
    if (
        os.getpriority(os.PRIO_PROCESS, 0) < LIMITS["nice"]
        or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider"
    ):
        raise SystemExit("Incorrect resource configuration")
    if any(os.environ.get(key) != (None if arm == "default" else "1") for key in THREAD_LIMITS):
        raise SystemExit("Unexpected model thread configuration")
    import numpy as np
    from decode_live_asr_models import measure, recognizer

    started = int(os.environ[PREFIX + "ORIGIN"])
    model = recognizer(arm, SPEC["models"]["moon_options"])
    constructed = perf_counter_ns()
    model.words(np.zeros(panel.SR, dtype=np.float32))
    ready = perf_counter_ns()
    warmup = {
        "launch_ms": (constructed - started) / 1e6,
        "warmup_ms": (ready - constructed) / 1e6,
        "ready_ms": (ready - started) / 1e6,
    }
    raw = []
    paced = []
    for row in block_rows(stage, block):
        data = panel.pcm(row)
        if sha(data) != row["pcm"]:
            raise ValueError("Unexpected waveform")
        audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        decoded, times = measure(model, audio)
        raw.append((row, decoded, times))
        if stage == DEV and arm == "feed" and len(paced) < 2 and row["kind"] != "brief":
            replay, actual = measure(model, audio, paced=True)
            paced.append(
                {
                    "id": row["id"],
                    "ms": actual,
                    "same_text": replay.text == decoded.text,
                    "same_output": replay == decoded,
                }
            )
    if hasattr(model, "close"):
        model.close()
    del model
    from decode_live_asr_metrics import score

    truth = {r["id"]: r for r in panel.panel(stage)}
    results = []
    for row, decoded, times in raw:
        results.append(
            {
                "id": row["id"],
                "team": row["team"],
                "kind": row["kind"],
                "ms": times,
                "text_digest": panel.signature(decoded.text),
                "output_digest": panel.signature([decoded.text, decoded.words]),
                "counts": score(truth[row["id"]], decoded),
            }
        )
    payload = {
        "warmup": warmup,
        "rows": results,
        "paced": paced,
        "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    write_json(Path(os.environ[PREFIX + "RESULT"]), payload)


def stop_reason(sample, min_swap, peak_bytes, remaining):
    if sample.pressure not in (1, 2):
        return "pressure"
    if sample.available < LIMITS["available_gib"] or sample.free < LIMITS["swap_free_mib"]:
        return "headroom"
    if sample.used > min_swap:
        return "swap_growth"
    if peak_bytes >= (LIMITS["max_mib"] - 32) * MIB:
        return "memory_cap"
    if remaining < 3:
        return "deadline"
    return None


class Guard:
    def __init__(self):
        self.end = slot_end()
        self.slot = Slot()
        self.low = float("inf")
        self.max_level = 0
        self.growth = 0

    @property
    def remaining(self):
        return (self.end - datetime.now(UTC)).total_seconds()

    def observe(self, peak=0):
        sample = self.slot.sample()
        self.slot.minimum_gb = min(self.slot.minimum_gb, sample.available)
        self.slot.minimum_swap_mib = min(self.slot.minimum_swap_mib, sample.free)
        self.low = min(self.low, sample.used)
        self.growth = max(self.growth, sample.used - self.low)
        self.max_level = max(self.max_level, sample.pressure)
        return stop_reason(sample, self.low, peak, self.remaining)

    def require(self):
        if reason := self.observe():
            raise SystemExit("Preflight blocked: " + reason)

    def start(self):
        output = subprocess.run(
            ["colab-pool", "status"],
            timeout=15,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        match = re.search(r"Memory:\s*([\d.]+) GB available", output)
        if not match or float(match[1]) < LIMITS["available_gib"]:
            raise SystemExit("Insufficient available memory")
        self.require()
        print(
            "preflight",
            match[1],
            self.slot.minimum_gb,
            self.slot.minimum_swap_mib,
            self.max_level,
            flush=True,
        )
        start = monotonic()
        with subprocess.Popen(
            ["vm_stat", "-c", "14", "1"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True
        ) as events:
            try:
                for line in events.stdout:
                    if not line.strip() or not line.lstrip()[0].isdigit():
                        continue
                    self.require()
                    if monotonic() - start >= LIMITS["stable_s"]:
                        return
            finally:
                if events.poll() is None:
                    events.terminate()
        raise SystemExit("Insufficient stability samples")


def run_worker(stage, block, arm, path, guard):
    env = environment() | {
        PREFIX + "PARENT": str(os.getpid()),
        PREFIX + "RESULT": str(path),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": "src:scripts:.",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if arm == "default":
        for key in THREAD_LIMITS:
            env.pop(key, None)
    tree = Tree()
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    reason = None
    begin = datetime.now(UTC)
    started = perf_counter_ns()
    env[PREFIX + "ORIGIN"] = str(started)
    child = subprocess.Popen(
        [sys.executable, "-B", "-u", HERE, "worker", stage, str(block), arm],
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
        "stage": stage,
        "arm": arm,
        "block": block,
        "start": begin.isoformat(),
        "end": guard.end.isoformat(),
        "elapsed_s": (perf_counter_ns() - started) / 1e9,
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


def path_of(stage, block, arm):
    return panel.ROOT / stage / f"{block}_{arm}.jsonl"


def run(stage):
    import decode_live_asr_report as report

    guard = Guard()
    selected = report.verify(DEV)["selected"] if stage == HELD else None
    cases = order(stage, selected)
    panel.confirm()
    panel.assets.verify()
    reference = panel.read(panel.DATA)["whisper"]
    whisper = (
        Path.home()
        / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots"
        / reference["revision"]
    )
    if digest(whisper / "model.bin") != reference["sha256"]:
        raise ValueError("Unexpected Whisper release")
    guard.start()
    for block, arm in cases:
        dest = path_of(stage, block, arm)
        if dest.is_file():
            report.load(stage, block, arm)
            continue
        attempt = dest.with_suffix(".interrupted.json")
        if attempt.exists():
            raise ValueError("Preserving previous interruption")
        guard.require()
        if guard.remaining < 15:
            raise SystemExit("Insufficient time for another block")
        write_json(attempt, {"stage": stage, "arm": arm, "block": block, "stop": "incomplete"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "worker.json"
            log = run_worker(stage, block, arm, path, guard)
            write_json(attempt, log)
            if log["stop"] or log["status"]:
                raise SystemExit("Interrupted, no retry")
            result = panel.read(path)
        report.save(stage, block, arm, result, log)
        attempt.unlink()
    report.publish(stage, selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "worker"))
    parser.add_argument("stage", choices=panel.SETS)
    parser.add_argument("block", nargs="?", type=int, choices=(0, 1))
    parser.add_argument("arm", nargs="?", choices=SPEC["models"]["ordered_blocks"][0])
    args = parser.parse_args()
    if args.action == "worker":
        worker(args.stage, args.block, args.arm)
    else:
        slot_end()
        os.setpriority(os.PRIO_PROCESS, 0, LIMITS["nice"])
        with panel.SEAL.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.stage)
