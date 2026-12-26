from __future__ import annotations

import ctypes
import fcntl
import os
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

from spoken_reasoning import OUT, ROOT, encode

CAP_MIB = 980
WINDOW_S = 0.12
STOP_AFTER_S = 7.5
STAGE_TIMEOUT_S = 2700
THREAD_LIMITS = (
    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "RAYON_NUM_THREADS",
)


class DarwinUsage(ctypes.Structure):
    _fields_ = [
        ("uuid", ctypes.c_ubyte * 16),
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("wakeups_and_pages", ctypes.c_uint64 * 4),
        ("resident_bytes", ctypes.c_uint64),
        ("physical_bytes", ctypes.c_uint64),
        ("timestamps_children_io_qos", ctypes.c_uint64 * 20),
        ("peak_physical_bytes", ctypes.c_uint64),
        ("counters", ctypes.c_uint64 * 6),
    ]


def pressure():
    level = ctypes.c_int()
    length = ctypes.c_size_t(ctypes.sizeof(level))
    lib = ctypes.CDLL(None, use_errno=True)
    if lib.sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(level), ctypes.byref(length), None, 0):
        raise OSError(ctypes.get_errno(), "Cannot read Darwin memory pressure")
    return level.value


def usage(pid):
    values = DarwinUsage()
    lib = ctypes.CDLL(None, use_errno=True)
    if lib.proc_pid_rusage(pid, 4, ctypes.byref(values)):
        raise OSError(ctypes.get_errno(), "Cannot read process memory")
    return values


def environment():
    return os.environ | dict.fromkeys(THREAD_LIMITS, "1") | dict(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", INKLING_SPEECH="onnx", ONNX_PROVIDER="CPUExecutionProvider",
    )


def preflight():
    if sys.platform != "darwin":
        raise RuntimeError("The frozen Accelerate bundle and memory guard require macOS")
    status = subprocess.run(
        ["colab-pool", "status"], timeout=15, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, text=True, check=True,
    ).stdout
    for line in status.splitlines():
        if line.startswith(("  Memory", "  mac ", "  vm ")):
            print("|".join(line.split("|")[:2]), flush=True)
    if pressure() != 1:
        raise SystemExit("Memory pressure elevated, leaving work untouched")


def supervise(proc, stage):
    started = time.monotonic()
    log = dict(
        stage=stage, started=datetime.now(timezone.utc).isoformat(), cap_mib=CAP_MIB,
        nice=os.getpriority(os.PRIO_PROCESS, 0), peak_rss_mib=0, peak_physical_mib=0, pauses=0,
    )
    paused = None
    try:
        while proc.poll() is None:
            now = time.monotonic()
            try:
                stats = usage(proc.pid)
            except OSError:
                if proc.poll() is None:
                    raise
                break
            log["peak_rss_mib"] = max(log["peak_rss_mib"], stats.resident_bytes / 2**20)
            log["peak_physical_mib"] = max(
                log["peak_physical_mib"], max(stats.physical_bytes, stats.peak_physical_bytes) / 2**20,
            )
            level = pressure()
            if level != 1 and paused is None:
                proc.send_signal(signal.SIGSTOP)
                paused = now
                log["pauses"] += 1
            if max(log["peak_rss_mib"], log["peak_physical_mib"]) > CAP_MIB:
                log["stop"] = "memory"
            elif level not in (1, 2) or (paused is not None and now - paused > STOP_AFTER_S):
                log["stop"] = "pressure"
            elif now - started > STAGE_TIMEOUT_S:
                log["stop"] = "timeout"
            if "stop" in log:
                break
            if level == 1 and paused is not None:
                proc.send_signal(signal.SIGCONT)
                paused = None
            try:
                proc.wait(timeout=WINDOW_S)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        log.update(elapsed_s=round(time.monotonic() - started, 3), status=proc.returncode, pressure=pressure())
        log["maxrss_mib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
        print(encode(log), flush=True)
        with (OUT / "guard.jsonl").open("a") as stream:
            print(encode(log), file=stream)
    if proc.returncode or log["maxrss_mib"] > CAP_MIB:
        raise SystemExit(75)


def guarded(stage, *, replay=None):
    OUT.mkdir(exist_ok=True, parents=True)
    os.setpriority(os.PRIO_PROCESS, 0, max(18, os.getpriority(os.PRIO_PROCESS, 0)))
    with (ROOT / "out/synthesis/spoken_reasoning/run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight()
        env = environment() | {"SPOKEN_REASONING_PARENT": str(os.getpid())}
        command = [sys.executable, "-u"]
        if replay is None:
            command += [str(ROOT / "scripts/benchmark_spoken_reasoning.py"), stage]
        else:
            command += [str(ROOT / "scripts/replay_spoken_reasoning.py"), stage, "--name", replay]
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL)
        supervise(proc, stage)
