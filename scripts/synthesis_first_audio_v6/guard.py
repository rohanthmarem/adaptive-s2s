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

HERE = ROOT / "experiments/synthesis/first_audio_v6/continuation"
MODULE = "scripts.synthesis_first_audio_v6"
WINDOWS = {
    "red": ("06:41:00", "06:41:45", 200),
    "green": ("06:59:30", "07:00:15", 200),
    "measure": ("07:36:30", "07:41:00", 1024),
}
PRIOR_LOCK = "0b16dc37ac772968ec996ee38c88b4512a77da1018ba3d89e1c2c184a1cc2d77"
PRIOR_STOP = "7d1a28d5924d7e359bb35f9668eb45643fcb3a2f1626956b0ec4ca4bfc38de5c"


def utc():
    return datetime.now(timezone.utc)


def moment(clock):
    return datetime.fromisoformat("2026-12-28T" + clock + "+00:00")


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def independent_status():
    from .study import LOCK, OUTPUT, RESULT, ROWS, fingerprint

    start, end, _ = WINDOWS["measure"]
    now = utc()
    receipt = HERE / "accounts.json"
    previous = HERE.parent
    if not moment(start) <= now < moment(end):
        raise SystemExit("Outside the approved continuation")
    if (fingerprint(previous / "measure.json") != PRIOR_STOP or fingerprint(previous / "lock.json") != PRIOR_LOCK
            or any(path.exists() for path in (LOCK, ROWS, RESULT, OUTPUT, receipt, HERE / "measure.json",
                                              previous / ROWS.name, previous / RESULT.name))):
        raise SystemExit("Changed prior evidence or attempted second run")
    entry = dict(start=now.isoformat(), prior_failure=PRIOR_STOP, prior_lock=PRIOR_LOCK,
                 independent=True, status=None, complete=False)
    try:
        with subprocess.Popen(["colab-pool", "status"], cwd=ROOT, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, text=True, start_new_session=True) as process:
            try:
                raw, _ = process.communicate(timeout=min(15, (moment(end) - now).total_seconds()))
            finally:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                entry["status"] = process.returncode
        if process.returncode or not all(any(line.startswith(prefix) for line in raw.splitlines())
                                         for prefix in ("  mac ", "  vm ", "  Memory")):
            raise SystemExit("Independent status failed")
        entry["complete"] = True
        return raw
    finally:
        write(receipt, entry | {"finish": utc().isoformat()})


def verify_continuation():
    from .study import check_lock, fingerprint

    original = HERE.parent / "lock.json"
    if fingerprint(original) != PRIOR_LOCK or fingerprint(HERE.parent / "measure.json") != PRIOR_STOP:
        raise SystemExit("Halted preflight changed")
    sealed = json.loads(original.read_bytes())
    runtime = "scripts/synthesis_first_audio_v6/guard.py"
    expected = sealed | {"sources": sealed["sources"] | {runtime: fingerprint(ROOT / runtime)}}
    if expected != check_lock():
        raise SystemExit("Only the runtime guard may differ from the halted preflight")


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
        self.status = None
        self.env = os.environ | dict.fromkeys(THREAD_LIMITS, "1") | dict(
            PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{ROOT / 'src'}:{ROOT}",
            HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false", ONNX_PROVIDER="CPUExecutionProvider",
            CUDA_VISIBLE_DEVICES="", INKLING_SPEECH="onnx", S2S_FOURIER_PROFILE="0",
            SYNTHESIS_V6_PARENT=str(os.getpid()),
        )
        self.env.pop("INKLING_KOKORO_CPU", None)

    def check(self, child=None, *, launch=False):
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
            rss, physical = self.device.memory(child.pid)
            self.rss = max(self.rss, rss)
            self.peak = max(self.peak, physical)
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
        if capture:
            if tag != "accounts" or args != ["colab-pool", "status"] or self.status is None:
                raise SystemExit("Missing independent preflight")
            verify_continuation()
            status, self.status = self.status, None
            return status
        begin = perf_counter_ns()
        env = self.env | {"SYNTHESIS_V6_START_NS": str(begin)}
        child = subprocess.Popen(
            args, cwd=ROOT, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
            text=True,
        )
        try:
            while child.poll() is None:
                self.check(child)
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
            independent_preflight="accounts.json",
        )
        write(self.path, record)
        print("V6 release", json.dumps(record), flush=True)


def run(stage):
    if stage != "measure":
        raise SystemExit("Only the registered measurement can continue")
    status = independent_status()
    guard = Window(stage)
    guard.status = status
    failure = None
    try:
        guard.preflight()
        from .study import measure

        measure(guard)
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        guard.finish(failure)


if __name__ == "__main__":
    run(sys.argv[1])
