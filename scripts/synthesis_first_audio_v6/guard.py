from __future__ import annotations

import ctypes
import json
import os
import resource
import signal
import subprocess
import sys
from contextlib import suppress
from dataclasses import asdict
from datetime import datetime, timezone
from threading import Event
from time import monotonic, perf_counter_ns

from scripts.synthesis_fast.guard import Darwin, ROOT, THREAD_LIMITS

HERE = ROOT / "experiments/synthesis/first_audio_v6"
MODULE = "scripts.synthesis_first_audio_v6"
WINDOWS = {
    "red": ("06:41:00", "06:41:45", 200),
    "green": ("06:59:30", "07:00:15", 200),
    "measure": ("07:28:00", "07:33:00", 1024),
}


def utc():
    return datetime.now(timezone.utc)


def moment(clock):
    return datetime.fromisoformat("2026-12-28T" + clock + "+00:00")


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


class Thermal:
    def __init__(self):
        self.foundation = ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        pointer = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = pointer
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = pointer
        send = ctypes.CFUNCTYPE(pointer, pointer, pointer)(("objc_msgSend", objc))
        self.read = ctypes.CFUNCTYPE(ctypes.c_long, pointer, pointer)(("objc_msgSend", objc))
        self.process = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
        self.selector = objc.sel_registerName(b"thermalState")
        if not self.process or not self.selector:
            raise RuntimeError("Cannot monitor thermal state")

    def __call__(self):
        return self.read(self.process, self.selector)


class Window:
    def __init__(self, stage):
        start, end, self.cap = WINDOWS[stage]
        self.stage = stage
        self.started = utc()
        self.end = moment(end)
        if not moment(start) <= self.started < self.end:
            raise SystemExit("Outside the assigned V6 window")
        self.clock = monotonic()
        self.deadline = self.clock + (self.end - self.started).total_seconds() - 0.5
        self.path = HERE / (stage + ".json")
        HERE.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise SystemExit("Retaining prior slot results")
        self.device = Darwin()
        self.first = self.last = self.device.sample()
        self.thermal = Thermal()
        self.hottest = self.thermal()
        self.low = self.first.swap_used_mib
        self.available = self.first.available_gib
        self.peak = self.growth = self.rss = 0.0
        self.checks = 0
        self.work = []
        self.status_exits = []
        self.env = os.environ | dict.fromkeys(THREAD_LIMITS, "1") | dict(
            PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{ROOT / 'src'}:{ROOT}",
            HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false", ONNX_PROVIDER="CPUExecutionProvider",
            CUDA_VISIBLE_DEVICES="", INKLING_SPEECH="onnx", S2S_FOURIER_PROFILE="0",
            SYNTHESIS_V6_PARENT=str(os.getpid()),
        )
        self.env.pop("INKLING_KOKORO_CPU", None)

    def check(self, child=None, *, launch=False, accounts=False):
        self.checks += 1
        self.last = s = self.device.sample()
        self.available = min(self.available, s.available_gib)
        self.hottest = max(self.hottest, self.thermal())
        self.growth = max(self.growth, s.swap_used_mib - self.low)
        self.low = min(self.low, s.swap_used_mib)
        rss = sum(
            resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ) / 2**20
        self.rss = max(self.rss, rss)
        if child is not None and child.poll() is None:
            try:
                if accounts:
                    from scripts.synthesis_first_audio_v3.secondary import status_memory

                    rss, physical = status_memory(self.device, child, self.status_exits)
                else:
                    rss, physical = self.device.memory(child.pid)
                self.rss = max(self.rss, rss)
                self.peak = max(self.peak, physical)
            except OSError:
                if child.poll() is None:
                    raise
        if monotonic() >= self.deadline or utc() >= self.end:
            raise SystemExit("Deadline")
        if self.hottest not in (0, 1):
            raise SystemExit("Serious thermal state")
        if self.first.pressure != 1 or s.pressure != 1:
            raise SystemExit("Memory pressure")
        if self.first.available_gib < 9 or s.available_gib < (9 if launch else 8):
            raise SystemExit("Insufficient available memory")
        if self.first.swapouts != s.swapouts or self.growth > 0:
            raise SystemExit("Swap changed")
        if max(self.peak, self.rss) >= self.cap:
            raise SystemExit("Combined memory cap")

    def preflight(self):
        wait = Event()
        deadline = monotonic() + (6 if self.stage == "measure" else 1)
        self.check(launch=True)
        while monotonic() < deadline:
            wait.wait(0.05)
            self.check(launch=True)

    def command(self, tag, args, *, capture=False):
        self.check(launch=True)
        begin = perf_counter_ns()
        env = self.env | {"SYNTHESIS_V6_START_NS": str(begin)}
        child = subprocess.Popen(
            args, cwd=ROOT, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else None, text=True,
        )
        try:
            while child.poll() is None:
                self.check(child, accounts=capture)
                if capture and perf_counter_ns() - begin >= 15e9:
                    raise SystemExit("Status probe timeout")
                with suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=0.025)
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            self.work.append(dict(task=tag, status=child.returncode, wall_s=(perf_counter_ns() - begin) / 1e9))
        self.check()
        if child.returncode:
            raise SystemExit(f"Failed {tag} ({child.returncode})")
        if capture:
            return child.stdout.read()

    def python(self, tag, *args):
        self.command(tag, [sys.executable, "-B", "-m", *map(str, args)])

    def finish(self, failure):
        record = dict(
            stage=self.stage, start=self.started.isoformat(), released=utc().isoformat(),
            elapsed_s=monotonic() - self.clock, failure=failure, commands=self.work,
            initial=asdict(self.first), final=asdict(self.last), checks=self.checks,
            maximum_thermal_state=self.hottest, peak_rss_mib=self.rss, peak_physical_mib=self.peak,
            combined_cap_mib=self.cap, minimum_available_gib=self.available,
            swap_growth_mib=self.growth, swapouts=self.last.swapouts - self.first.swapouts,
            status_helper_exits=self.status_exits,
        )
        write(self.path, record)
        print("V6 release", json.dumps(record), flush=True)


def run(stage):
    guard = Window(stage)
    failure = None
    try:
        guard.preflight()
        if stage == "measure":
            from .study import measure

            measure(guard)
        else:
            guard.python(stage, "unittest", "discover", "-s", "tests", "-p", "test_synthesis_first_audio_v6.py", "-v")
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        guard.finish(failure)


if __name__ == "__main__":
    run(sys.argv[1])
