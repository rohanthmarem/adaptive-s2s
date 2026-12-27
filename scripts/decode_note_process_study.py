from __future__ import annotations

import argparse
import ctypes
import fcntl
import os
import resource
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import decode_note_order as order
import decode_note_study as study
from guard_spoken_reasoning import usage
from spoken_reasoning import ROOT, digest, encode, write_json

HERE = Path(__file__).resolve()
SPEC = study.SPEC.with_name("process_protocol.json")
WORK = study.WORK / "process"
CASES = [(seconds, arm) for seconds, arms in ((600, "BAAB"), (0, "ABBA"), (60, "ABBA")) for arm in arms]
TIMEOUT = {600: 52, 0: 90, 60: 24}
PARENT = "DECODE_NOTE_ASR_PARENT"
PROBE = HERE.with_name("decode_note_process_probe.py")


def members(group):
    pids = (ctypes.c_int * 64)()
    count = ctypes.CDLL(None, use_errno=True).proc_listpgrppids(group, pids, ctypes.sizeof(pids))
    if count < 0 or count >= len(pids):
        raise OSError("Unable to enumerate foreground and recognizer")
    return set(pids[:count])


def snapshot(group):
    sample = {}
    for pid in members(group):
        try:
            sample[pid] = usage(pid)
        except OSError:
            if pid in members(group):
                raise
    rss = sum(s.resident_bytes for s in sample.values())
    bound = sum(max(s.peak_physical_bytes, s.physical_bytes, s.resident_bytes) for s in sample.values())
    parent = sample[group].resident_bytes if group in sample else 0
    return sample, rss, bound, parent


def register():
    config = study.read(order.SPEC)
    config["order_registration"] = digest(order.SPEC)
    config["order"] = CASES
    config["arms"]["B"] = "ASR_before_voice_import_isolated_when_duration_at_least_600s"
    config["guard"].update(timeout_by_seconds={str(k): v for k, v in TIMEOUT.items()}, sample_seconds=0.045)
    config["decision"].update(
        primary_peak="max(parent_ru_maxrss, sampled_simultaneous_rss, max_parent_rss_during_child_plus_child_ru_maxrss)",
        short_control_seconds=60,
        wall_time_gate_seconds=[0, 600, 60],
        short_processes=1,
        long_processes=2,
    )
    for path in (HERE, PROBE, HERE.with_name("decode_note_process.py"), order.SPEC):
        config["sources"][str(path.relative_to(ROOT))] = digest(path)
    return config


def worker(index):
    if os.environ.get("DECODE_NOTE_PARENT") != str(os.getppid()):
        raise SystemExit("Use external guard")
    settings = {"SPEC": SPEC, "WORK": WORK, "CASES": CASES}
    with patch.multiple(study, **settings), patch.multiple(order, **settings):
        if CASES[index][1] == "A":
            study.worker(index)
            return

        import decode_note_process as process
        import decode_note_serial as serial

        with (
            patch.object(serial, "NoteASR", process.ProcessNoteASR),
            patch.object(process, "WORKER", PROBE),
            patch.dict(
                os.environ,
                {PARENT: str(os.getpid()), "DECODE_NOTE_ASR_STATS": str(WORK / f"asr-{index}.json")},
            ),
        ):
            order.worker(index)
    report = WORK / f"worker-{index}.json"
    row = study.read(report)
    child_path = WORK / f"asr-{index}.json"
    if child_path.exists():
        child = study.read(child_path)
        row["mel"] = child.pop("mel")
        row["shape"] = child.pop("shape")
        child["reaped_peak"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        row["asr_worker"] = child
        write_json(report, row)


class Tree:
    def __init__(self):
        self.peak = self.bound = self.processes = 0
        self.overlap = {}
        self.rss_at_peak = []

    def update(self, group):
        sample, rss, bound, parent = snapshot(group)
        self.processes = max(self.processes, len(sample))
        if rss > self.peak:
            self.peak = rss
            self.rss_at_peak = sorted(s.resident_bytes for s in sample.values())
        self.bound = max(self.bound, bound)
        for pid in sample.keys() - {group}:
            self.overlap[pid] = max(self.overlap.get(pid, 0), parent)

    def values(self):
        return {
            "sampled_peak_mib": round(self.bound / 2**20, 4),
            "sum_rss_bytes": self.peak,
            "rss_at_peak_bytes": self.rss_at_peak,
            "processes": self.processes,
        }

    def qualify(self, row):
        isolated = row["arm"] == "B" and row["duration"] != 60
        if ("asr_worker" in row) != isolated:
            raise ValueError("Unexpected process path")
        peak = max(self.peak, row["stages"]["finish"][1])
        overlap = 0
        if isolated:
            child = row["asr_worker"]
            overlap = self.overlap.get(child.pop("pid"), 0)
            if not overlap:
                raise ValueError("No concurrent RSS samples")
            peak = max(peak, overlap + max(child["reaped_peak"], child["stages"]["finish"][1]))
        if peak >= study.LIMIT * 2**20:
            raise ValueError("Combined high-water mark above limit")
        row["guard"].update(peak_bytes=peak, concurrent_parent_bytes=overlap)


def supervise(index, state, slot, gb, latest):
    seconds, _ = CASES[index]
    env = study.environment() | {
        "DECODE_NOTE_PARENT": str(os.getpid()),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "out/e2v_study/lib:src:scripts:out/encoder_v6/lib",
    }
    stats = {"index": index, "start": datetime.now(UTC).isoformat(), "gb": gb}
    tree = Tree()
    low, growth, reason = state.used, 0, None
    start = monotonic()
    child = subprocess.Popen(
        [sys.executable, "-B", "-u", HERE, "worker", str(index)],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        env=env,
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
            if state.pressure != 1 or growth > 8 or slot.check(state.free):
                reason = "memory_pressure"
            if tree.bound >= (study.LIMIT - 32) * 2**20:
                reason = "sum_memory"
            if monotonic() - start >= TIMEOUT[seconds] or datetime.now(UTC) >= latest:
                reason = "time"
            if reason or child.returncode is not None:
                break
    finally:
        if child.poll() is None or child.returncode:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=2)
        stats.update(
            elapsed_s=round(monotonic() - start, 5),
            swap_growth_mib=growth,
            returncode=child.returncode,
            stop=reason,
            min_free_swap_mib=slot.minimum_swap_mib,
            **tree.values(),
        )
        with (WORK / "guard.jsonl").open("a") as output:
            print(encode(stats), file=output)
    if reason or child.returncode:
        raise SystemExit(encode(stats))
    row = study.read(WORK / f"worker-{index}.json")
    row["guard"] = stats
    tree.qualify(row)
    return row


def run(index):
    spec = study.read(SPEC)
    if not 0 <= index < len(CASES) or list(CASES[index]) != spec["order"][index]:
        raise ValueError("Unknown arm")
    for label in ("worker", "run", "asr"):
        if (WORK / f"{label}-{index}.json").exists():
            raise ValueError("Preserve prior attempts")
    for name, expected in spec["sources"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed source {name}")
    first, latest = [datetime.fromisoformat(os.environ["DECODE_NOTE_" + k]) for k in ("FROM", "UNTIL")]
    if not first <= datetime.now(UTC) < latest:
        raise SystemExit("Outside agreed CPU window")
    slot = study.Slot()
    state, gb = study.ready(slot)
    if (latest - datetime.now(UTC)).total_seconds() < TIMEOUT[CASES[index][0]] + 2:
        raise SystemExit("Insufficient time")
    if digest(study.MODEL / "model.bin") != study.ASR_WEIGHTS:
        raise ValueError("Changed model")
    row = supervise(index, state, slot, gb, latest)
    write_json(WORK / f"run-{index}.json", row)
    stats = row["guard"]
    print(
        encode(
            {
                "index": index,
                "arm": row["arm"],
                "words": row["word_count"],
                "seconds": stats["elapsed_s"],
                "peak": stats["peak_bytes"] / 2**20,
                "simultaneous": stats["sum_rss_bytes"] / 2**20,
                "growth": stats["swap_growth_mib"],
                "archive": row["files"] == spec["reference"],
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "worker", "run"))
    parser.add_argument("indices", nargs="*", type=int)
    args = parser.parse_args()
    if args.action == "freeze":
        if SPEC.exists():
            raise ValueError("Protocol already frozen")
        write_json(SPEC, register())
        return
    if args.action == "worker":
        worker(*args.indices)
        return
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    WORK.mkdir(parents=True, exist_ok=True)
    with (study.WORK / "guard.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index in args.indices:
            run(index)


if __name__ == "__main__":
    main()
