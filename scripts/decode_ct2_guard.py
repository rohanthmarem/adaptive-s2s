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
from pathlib import Path
from time import monotonic

from decode_release_guard import competing, sample
from guard_spoken_reasoning import environment, usage
from spoken_reasoning import ROOT, encode
from synthesis_focus_slot import Slot

WORK = ROOT / "out/decode/ct2-scope"


def isolated():
    for folder in ("home", "tmp", "cache", "logs", "modules"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    return environment() | {
        "HOME": str(WORK / "home"),
        "TMPDIR": str(WORK / "tmp"),
        "XDG_CACHE_HOME": str(WORK / "cache"),
        "HF_HOME": str(WORK / "home/hf"),
        "CLANG_MODULE_CACHE_PATH": str(WORK / "modules"),
        "CMAKE_BUILD_PARALLEL_LEVEL": "1",
        "CCACHE_DISABLE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"),
        "DECODE_CT2_PARENT": str(os.getpid()),
        "DECODE_CT2_MODEL_ROOT": str(Path.home() / ".cache/huggingface/hub"),
        "CUDA_VISIBLE_DEVICES": "",
    }


def process_tree(root, listing):
    rows = {}
    for line in listing.splitlines():
        if line.strip():
            pid, parent, rss, cpu, exe = line.split(None, 4)
            rows[int(pid)] = int(parent), int(rss) / 1024, float(cpu), Path(exe).name.lower()
    members = {root}
    while children := {pid for pid, row in rows.items() if row[0] in members} - members:
        members.update(children)
    peak, other = 0, None
    for pid, (_, rss, cpu, name) in rows.items():
        if pid in members:
            peak = max(peak, rss)
        elif pid != os.getpid() and (
            name in {"llama-server", "mlx_lm", "inkling", "inkling-opening", "whisper-cli"}
            or (("python" in name or name == "ffmpeg") and rss >= 120 and cpu >= 1)
        ):
            other = pid
    return members, peak, other


def inventory(root):
    listing = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,rss=,%cpu=,comm="], stdin=subprocess.DEVNULL, timeout=2, text=True
    )
    return process_tree(root, listing)


def measure(pid):
    info = usage(pid)
    return max(info.resident_bytes, info.physical_bytes, info.peak_physical_bytes) / 2**20


def stop_tree(child):
    if child.poll() is not None:
        return
    try:
        members, _, _ = inventory(child.pid)
        for pid in members - {child.pid}:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=2)


def remaining():
    start, end = [datetime.fromisoformat(os.environ["DECODE_CT2_" + key]) for key in ("FROM", "UNTIL")]
    now = datetime.now(UTC)
    if not start <= now < end:
        raise SystemExit("Outside agreed CPU window")
    return (end - now).total_seconds()


def supervise(command, tag, seconds):
    if not command or not tag.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Command and label required")
    if not 0 < seconds <= 40 or remaining() < seconds + 15:
        raise ValueError("Payload outside time limit")
    slot = Slot()
    initial = slot.sample()
    if initial.pressure != 1 or not initial.safe() or competing():
        raise SystemExit(f"CPU preflight declined {initial}")
    low, available, cap = slot.start()
    if slot.sample().pressure != 1 or competing() or remaining() < seconds + 3:
        raise SystemExit("CPU window is no longer clear")
    slot.check(initial.free)
    start_outs = sample()["outs"]
    env = isolated()
    run = datetime.now(UTC).isoformat()
    started = monotonic()
    peak = growth = 0.0
    stop = None
    seen = set()
    high_pressure = 1
    next_scan = 0
    child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    try:
        while True:
            with suppress(subprocess.TimeoutExpired):
                child.wait(timeout=0.05)
            if child.returncode is None:
                try:
                    peak = max(peak, measure(child.pid))
                except OSError:
                    if child.poll() is None:
                        raise
                if monotonic() >= next_scan:
                    members, rss, conflict = inventory(child.pid)
                    seen.update(members)
                    peak = max(peak, rss)
                    for pid in members - {child.pid}:
                        try:
                            peak = max(peak, measure(pid))
                        except OSError:
                            if pid in inventory(child.pid)[0]:
                                raise
                    if conflict is not None:
                        stop = f"competing:{conflict}"
                    next_scan = monotonic() + (0 if len(members) > 1 else 0.2)
            state = slot.sample()
            high_pressure = max(high_pressure, state.pressure)
            low = min(low, state.used)
            growth = max(growth, state.used - low)
            if state.pressure != 1 or growth:
                stop = "pressure_or_swap"
            if reason := slot.check(state.free):
                stop = reason
            if peak >= cap - 24:
                stop = "memory"
            if monotonic() - started >= seconds:
                stop = "time"
            if stop or child.returncode is not None:
                break
    except BaseException:
        stop = "monitor_failure"
        raise
    finally:
        stop_tree(child)
        sampled = peak
        peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20)
        outs = sample()["outs"] - start_outs
        if outs or peak >= cap:
            stop = stop or "memory_or_swapout"
        record = {
            "tag": tag,
            "start": run,
            "initial_gib": round(available, 3),
            "cap_mib": cap,
            "sampled_peak_mib": round(sampled, 3),
            "peak_mib": round(peak, 3),
            "processes_seen": len(seen),
            "elapsed_s": round(monotonic() - started, 3),
            "peak_pressure": high_pressure,
            "min_available_gib": round(slot.minimum_gb, 3),
            "min_free_swap_mib": round(slot.minimum_swap_mib, 3),
            "swap_growth_mib": growth,
            "swapouts": outs,
            "stop": stop,
            "status": child.returncode,
        }
        with (WORK / "logs/guard.jsonl").open("a") as stream:
            print(encode(record), file=stream)
        print(encode(record), file=sys.stderr)
    if child.returncode or stop:
        raise SystemExit("Stopped guarded payload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "guard.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(args.command, args.tag, 40)
