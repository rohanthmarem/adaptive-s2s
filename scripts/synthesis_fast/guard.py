from __future__ import annotations

import ctypes
import errno
import os
import resource
import signal
import subprocess
import sys
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from time import monotonic, perf_counter_ns

from scripts.build_synthesis_cpu import ROOT

START_GIB = 10.6
STOP_GIB = 7
START_SWAP_MIB = 800
STOP_SWAP_MIB = 580
CAP_MIB = 1.4 * 1024
GROWTH_MIB = 8
STABLE_S = 60
INTERVAL_S = 0.06
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")


class VM(ctypes.Structure):
    _fields_ = [
        ("free", ctypes.c_uint32), ("active", ctypes.c_uint32), ("inactive", ctypes.c_uint32),
        ("wired", ctypes.c_uint32), ("lifetime", ctypes.c_uint64 * 9), ("purgeable", ctypes.c_uint32),
        ("speculative", ctypes.c_uint32), ("compressed", ctypes.c_uint64 * 3), ("swapouts", ctypes.c_uint64),
        ("other", ctypes.c_uint64 * 48),
    ]


class Swap(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64), ("available", ctypes.c_uint64), ("used", ctypes.c_uint64),
        ("page_size", ctypes.c_uint32), ("encrypted", ctypes.c_int),
    ]


class Usage(ctypes.Structure):
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16), ("times", ctypes.c_uint64 * 6),
        ("rss", ctypes.c_uint64), ("physical", ctypes.c_uint64), ("activity", ctypes.c_uint64 * 20),
        ("peak_physical", ctypes.c_uint64), ("counters", ctypes.c_uint64 * 6),
    ]


@dataclass(frozen=True, slots=True)
class Sample:
    available_gib: float
    swap_free_mib: float
    swap_used_mib: float
    swapouts: int
    pressure: int


class Darwin:
    def __init__(self):
        if sys.platform != "darwin":
            raise RuntimeError("This memory guard requires Darwin")
        self.lib = ctypes.CDLL(None, use_errno=True)
        self.port = self.lib.mach_host_self()

    def sysctl(self, name, result):
        length = ctypes.c_size_t(ctypes.sizeof(result))
        if self.lib.sysctlbyname(name, ctypes.byref(result), ctypes.byref(length), None, 0):
            raise OSError(ctypes.get_errno(), name.decode())
        return result

    def sample(self):
        vm = VM()
        count = ctypes.c_uint32(ctypes.sizeof(vm) // 4)
        if self.lib.host_statistics64(self.port, 4, ctypes.byref(vm), ctypes.byref(count)) or count.value < 34:
            raise OSError("Could not read swapouts")
        swap = self.sysctl(b"vm.swapusage", Swap())
        pressure = self.sysctl(b"kern.memorystatus_vm_pressure_level", ctypes.c_int()).value
        available = (vm.free + vm.inactive + vm.purgeable) * resource.getpagesize() / 2**30
        return Sample(available, swap.available / 2**20, swap.used / 2**20, vm.swapouts, pressure)

    def memory(self, group):
        pids = (ctypes.c_int * 64)()
        result = self.lib.proc_listpgrppids(group, pids, ctypes.sizeof(pids))
        if result < 0 or pids[-1]:
            raise OSError("Cannot enumerate synthesis processes")
        rss = physical = 0
        for pid in {group, os.getpid(), *pids} - {0}:
            usage = Usage()
            if self.lib.proc_pid_rusage(pid, 4, ctypes.byref(usage)):
                if ctypes.get_errno() == errno.ESRCH and pid != os.getpid():
                    continue
                raise OSError(ctypes.get_errno(), "Cannot measure synthesis process")
            rss += usage.rss
            physical += max(usage.physical, usage.peak_physical)
        return rss / 2**20, physical / 2**20


def stop_reason(sample, initial, low_swap_used, peak, launch):
    if sample.pressure != 1:
        return "pressure"
    if sample.available_gib < (START_GIB if launch else STOP_GIB):
        return "available_memory"
    if sample.swap_free_mib < (START_SWAP_MIB if launch else STOP_SWAP_MIB):
        return "free_swap"
    if sample.swapouts != initial.swapouts:
        return "swapouts"
    if sample.swap_used_mib - low_swap_used > (0 if launch else GROWTH_MIB):
        return "swap_growth"
    if peak >= CAP_MIB:
        return "memory_cap"
    return None


def environment(home):
    return os.environ | dict.fromkeys(THREAD_LIMITS, "1") | dict(
        PYTHONPATH=f"{ROOT}/src:{ROOT}/scripts", HOME=str(home), CLANG_MODULE_CACHE_PATH=str(home / "modules"),
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
        HF_HOME=os.environ.get("HF_HOME", str(os.path.expanduser("~/.cache/huggingface"))),
        TOKENIZERS_PARALLELISM="false", ONNX_PROVIDER="CPUExecutionProvider", INKLING_SPEECH="onnx",
    )


class Slot:
    def __init__(self, until, home):
        if until.tzinfo is None or until <= datetime.now(timezone.utc):
            raise ValueError("A future timezone-aware cutoff is required")
        self.until = until
        self.system = Darwin()
        self.env = environment(home)
        self.initial = self.system.sample()
        self.low = self.initial.swap_used_mib
        self.started = monotonic()
        self.history = []
        self.last = self.initial
        self.ready = False

    def check(self, peak=0, launch=False):
        self.last = self.system.sample()
        self.low = min(self.low, self.last.swap_used_mib)
        reason = stop_reason(self.last, self.initial, self.low, peak, launch or not self.ready)
        if datetime.now(timezone.utc) >= self.until:
            reason = "deadline"
        if reason:
            raise SystemExit(f"Guard stopped on {reason}, peak {peak:.1f} MiB, {self.last}")

    def preflight(self):
        print("Preflight", self.initial, flush=True)
        if reason := stop_reason(self.initial, self.initial, self.low, 0, True):
            raise SystemExit(f"Preflight stopped on {reason}")
        stats = subprocess.check_output(["vm_stat"], text=True, timeout=3, stdin=subprocess.DEVNULL)
        if int(stats.split("Swapouts:")[1].split(".")[0].strip()) != self.initial.swapouts:
            raise SystemExit("Changed or incompatible swap counter")
        self.check()
        with subprocess.Popen(
            ["vm_stat", "-c", str(STABLE_S + 5), "1"], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, text=True,
        ) as monitor:
            try:
                for line in monitor.stdout:
                    if not line.strip() or not line.lstrip()[0].isdigit():
                        continue
                    self.check()
                    if monotonic() - self.started >= STABLE_S:
                        self.ready = True
                        print("Cleared", self.last, flush=True)
                        return
            finally:
                if monitor.poll() is None:
                    monitor.terminate()
        raise SystemExit("Incomplete memory preflight")

    def run(self, label, *args):
        if not self.ready:
            raise RuntimeError("A stable preflight is required")
        self.check(launch=True)
        metrics = dict(label=label, peak_rss_mib=0, peak_physical_mib=0, min_available_gib=self.last.available_gib,
                       min_swap_mib=self.last.swap_free_mib, growth_mib=0)
        started = perf_counter_ns()
        command = [sys.executable, "-B", "-m", "scripts.synthesis_fast.worker", *map(str, args)]
        child = subprocess.Popen(
            command, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
            env=self.env | {"SYNTHESIS_FAST_START_NS": str(started), "SYNTHESIS_FAST_PARENT": str(os.getpid())},
        )
        try:
            while child.poll() is None:
                rss, physical = self.system.memory(child.pid)
                self.check(max(rss, physical))
                metrics["peak_rss_mib"] = max(metrics["peak_rss_mib"], rss)
                metrics["peak_physical_mib"] = max(metrics["peak_physical_mib"], physical)
                metrics["min_available_gib"] = min(metrics["min_available_gib"], self.last.available_gib)
                metrics["min_swap_mib"] = min(metrics["min_swap_mib"], self.last.swap_free_mib)
                metrics["growth_mib"] = max(metrics["growth_mib"], self.last.swap_used_mib - self.low)
                try:
                    child.wait(timeout=INTERVAL_S)
                except subprocess.TimeoutExpired:
                    continue
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
            child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
            self.check(child_peak + resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            metrics["wall_s"] = (perf_counter_ns() - started) / 1e9
            self.history.append(metrics)

    def summary(self):
        self.check()
        return dict(
            jobs=len(self.history), stable_s=STABLE_S, poll_s=INTERVAL_S, rss_cap_mib=CAP_MIB,
            launch_available_gib=START_GIB, launch_swap_mib=START_SWAP_MIB, running_available_gib=STOP_GIB,
            running_swap_mib=STOP_SWAP_MIB, allowed_growth_mib=GROWTH_MIB,
            elapsed_s=round(monotonic() - self.started, 3),
            min_available_gib=round(min(x["min_available_gib"] for x in self.history), 3),
            min_swap_mib=round(min(x["min_swap_mib"] for x in self.history), 3),
            sampled_combined_rss_mib=round(max(x["peak_rss_mib"] for x in self.history), 3),
            peak_child_rss_mib=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 3),
            peak_controller_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3),
            peak_physical_mib=round(max(x["peak_physical_mib"] for x in self.history), 3),
            max_swap_growth_mib=round(max(x["growth_mib"] for x in self.history), 3),
            swapouts=self.last.swapouts - self.initial.swapouts,
        )
