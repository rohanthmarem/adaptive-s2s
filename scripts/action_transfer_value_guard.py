import fcntl
import json
import os
import resource
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

import action_transfer_guard as limits
from action_transfer_stage import CACHE
from guard_spoken_reasoning import environment, pressure, usage
from synthesis_focus_guard import swap

ROOT = CACHE / "value"
CAP_MIB = 176
LIMIT_S = 60


def workers():
    data = subprocess.check_output(
        ["ps", "-axo", "pid=,rss=,%cpu=,comm=,args="], stdin=subprocess.DEVNULL, timeout=3, text=True
    )
    for line in data.splitlines():
        row = line.split(None, 4)
        if len(row) < 5:
            continue
        pid, rss, cpu, command, args = row
        if int(pid) == os.getpid():
            continue
        name = Path(command).name.lower()
        if any(key in name for key in ("ffmpeg", "ollama", "llama-server", "mlx_lm", "whisper-cli")):
            yield int(pid)
        if (
            "python" in name
            and "run_v6_colab.py" not in args
            and (
                int(rss) >= 120 * 1024
                or (
                    float(cpu) >= 12
                    and any(x in args for x in ("scripts/", "encoder_v6/", "torch", "mlx", "train", "infer"))
                )
                or any(x in args for x in ("low_cpu.py", "schedule_voice", "renderer.py"))
            )
        ):
            yield int(pid)


def guard(args):
    if not args:
        raise ValueError("Missing stage")
    if args[0] in ("test", "tests") and len(args) == 1:
        pattern = "test_action_transfer_value*.py" if args[0] == "test" else "test_action_transfer*.py"
        command = ["-m", "unittest", "discover", "-s", "tests", "-p", pattern]
    else:
        command = [str(Path(__file__).with_name("action_transfer_value_study.py")), *args]
    if active := list(workers()):
        raise SystemExit(f"Busy local jobs {active}")
    os.setpriority(os.PRIO_PROCESS, 0, 16)
    initial, available, pages = limits.stable_preflight(contour=True, replay=True)
    if list(workers()):
        raise SystemExit("Busy during preflight")
    started = monotonic()
    peak = growth = 0.0
    least = pages["free_mib"]
    peak_pressure = pressure()
    last_check = 0.0
    stop = None

    def check(proc):
        nonlocal peak, growth, least, peak_pressure, last_check
        used, free = swap()
        growth = max(growth, used - initial)
        least = min(least, free)
        level = pressure()
        peak_pressure = max(peak_pressure, level)
        if growth >= 16 or free < 900:
            return "swap"
        if level not in (1, 2):
            return "pressure"
        if monotonic() - started >= LIMIT_S:
            return "time"
        if peak >= CAP_MIB:
            return "memory"
        if proc and monotonic() - last_check > 0.6:
            last_check = monotonic()
            if set(workers()) - {proc.pid}:
                return "concurrent worker"
        return None

    if check(None):
        raise SystemExit("Unstable preflight")
    proc = subprocess.Popen(
        [sys.executable, "-B", "-u", *command],
        stdin=subprocess.DEVNULL,
        env=environment() | {"CUDA_VISIBLE_DEVICES": "", "DRAFT_GUARD": str(os.getpid())},
    )
    try:
        while proc.poll() is None:
            try:
                state = usage(proc.pid)
            except OSError:
                if proc.poll() is None:
                    raise
                break
            peak = max(
                peak, max(state.resident_bytes, state.physical_bytes, state.peak_physical_bytes) / 2**20
            )
            stop = check(proc)
            if stop:
                break
            try:
                proc.wait(timeout=0.06)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20)
        stop = stop or check(None)
        report = {
            "args": args,
            "ended_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "elapsed": round(monotonic() - started, 3),
            "available_before_gb": available,
            "preflight": pages,
            "pressure": peak_pressure,
            "peak_mib": round(peak, 3),
            "growth_mib": round(growth, 3),
            "free_mib": round(least, 3),
            "status": proc.returncode,
            "stop": stop,
        }
        with (ROOT / "guard.jsonl").open("a") as f:
            print(json.dumps(report), file=f)
        print(json.dumps(report), flush=True)
    if stop or proc.returncode:
        raise SystemExit(75)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard(sys.argv[1:])
