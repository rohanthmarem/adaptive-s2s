from __future__ import annotations

import ctypes as c
import errno
import os
import resource
import selectors
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import UTC, datetime
from threading import Event
from time import monotonic, perf_counter_ns, process_time

from scripts.decode_d18_guard import Mac, Swap, VM
from scripts.decode_d18_launch import parse
from scripts.decode_d18_pilot_guard import Budget, Sample, controllers, require
from scripts.decode_d18_shadow_admission import processes
from scripts.decode_live_asr_gamma.efficient.thread_count import TaskInfo

PERIOD = 0.04


class Kernel(Mac):
    def read(self, rss):
        vm = VM()
        count = c.c_uint32(c.sizeof(vm) // 4)
        require(self.lib.host_statistics64(self.port, 4, c.byref(vm), c.byref(count)) == 0
                and count.value >= 36, "host_vm")
        swap = self.value(b"vm.swapusage", Swap())
        return Sample(
            (vm.free + vm.inactive) * self.page_gib, vm.external * self.page_gib,
            swap.available / 2**20, swap.used / 2**20, vm.swapouts,
            self.value(b"kern.memorystatus_vm_pressure_level", c.c_int()).value, rss,
        )

    def group(self, pid):
        members = (c.c_int * 64)()
        api = c.CDLL(None, use_errno=True)
        n = api.proc_listpgrppids(pid, members, c.sizeof(members))
        if n < 0:
            if c.get_errno() == errno.ESRCH:
                return []
            raise OSError(c.get_errno(), "proc_listpgrppids")
        require(n < len(members), "group_size")
        return members[:n]

    def task(self, pid):
        info = TaskInfo()
        size = c.sizeof(info)
        if self.lib.proc_pidinfo(pid, 4, 0, c.byref(info), size) != size:
            raise OSError("proc_pidinfo")
        return info.timing_and_memory[1], info.thread_count


def group_memory(proc, kernel):
    rss = threads = count = 0
    try:
        pids = kernel.group(proc.pid)
        if proc.pid not in pids:
            require(proc.poll() is not None, "lost_worker")
            return 0, 0, 0
        for pid in pids:
            try:
                size, number = kernel.task(pid)
            except OSError:
                if pid != proc.pid:
                    try:
                        os.getpgid(pid)
                    except ProcessLookupError:
                        continue
                raise
            rss += size
            threads += number
            count += 1
    except OSError:
        if proc.poll() is None:
            raise
        return 0, 0, 0
    return rss, threads, count


class Records:
    def __init__(self, callback):
        self.pending = bytearray()
        self.complete = False
        self.receive = callback

    def feed(self, data):
        self.pending.extend(data)
        require(len(self.pending) <= 2**20, "oversize")
        while b"\n" in self.pending:
            line, _, self.pending = self.pending.partition(b"\n")
            require(not self.complete, "trailing_record")
            kind, values = parse(bytes(line))
            require(isinstance(values, dict), "record")
            self.receive(kind, values)
            self.complete = kind == "complete"

    def finish(self):
        require(self.complete and not self.pending, "incomplete")


class Supervisor:
    def __init__(self, deadline, cap_mib, spec):
        self.deadline, self.spec = deadline, spec
        self.kernel = Kernel()
        self.budget = Budget(cap_mib)
        self.guard = self.budget.report
        self.guard.update(max_interval_s=0, launches=0, threads=0, processes=0)
        self.last = None

    def admission(self):
        found = controllers(self.spec, processes())
        require(not any(link["pid"] in found for link in self.spec["chain"]), "remote_present")
        self.guard["archiver"] = self.spec["archive"]["pid"] in found

    def sample(self, worker=None, *, active=False, peak=0):
        require((self.deadline - datetime.now(UTC)).total_seconds() > 2, "deadline")
        now = monotonic()
        if self.last is not None:
            self.guard["max_interval_s"] = max(self.guard["max_interval_s"], now - self.last)
        self.last = now
        if worker is not None:
            rss, threads, count = group_memory(worker, self.kernel)
            peak = max(peak, rss)
            self.guard["threads"] = max(self.guard["threads"], threads)
            self.guard["processes"] = max(self.guard["processes"], count)
        parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        self.budget.observe(self.kernel.read(parent + peak), active=active)

    def preflight(self):
        self.sample()
        self.admission()
        self.sample()
        start = self.last
        wait = Event()
        while self.last - start < 10:
            wait.wait(max(0, self.last + PERIOD - monotonic()))
            self.sample()
        self.guard["stable_s"] = self.last - start
        self.guard["preflight"] = self.guard.copy()

    def collect(self, proc, fd, receive):
        records = Records(receive)
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            eof = False
            while True:
                self.sample(proc, active=True)
                pending = max(0, self.last + PERIOD - monotonic())
                if eof:
                    try:
                        proc.wait(timeout=pending)
                    except subprocess.TimeoutExpired:
                        continue
                    break
                if selector.select(pending):
                    chunk = os.read(fd, 65536)
                    if chunk:
                        records.feed(chunk)
                    else:
                        eof = True
        require(proc.returncode == 0, "child_exit")
        records.finish()
        require(not self.kernel.group(proc.pid), "descendant")
        self.sample(active=True, peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

    def launch(self, args, receive):
        self.admission()
        self.sample()
        env = os.environ.copy()
        for key in ("MOONSHINE_ORT_SINGLE_THREAD", "ADAPTIVE_ASR_SESSION", "PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)
        for key in ("OMP", "MKL", "NUMEXPR", "OPENBLAS", "BLIS", "RAYON"):
            env[key + "_NUM_THREADS"] = "1"
        env.update(
            VECLIB_MAXIMUM_THREADS="1", OMP_THREAD_LIMIT="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
            INKLING_SPEECH="onnx", ONNX_PROVIDER="CPUExecutionProvider",
            TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="",
            PYTHONDONTWRITEBYTECODE="1", PYTORCH_ENABLE_MPS_FALLBACK="0",
        )
        read_fd, write_fd = os.pipe()
        before = os.times()
        origin = perf_counter_ns()
        proc = None
        try:
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-I", "-S", "-B", "-u", *args, str(write_fd), str(origin)],
                    pass_fds=(write_fd,), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, start_new_session=True, env=env,
                )
            finally:
                os.close(write_fd)
            self.guard["launches"] += 1
            self.collect(proc, read_fd, receive)
        finally:
            os.close(read_fd)
            if proc is not None and proc.poll() is None:
                with suppress(ProcessLookupError):
                    if os.getpgid(proc.pid) == proc.pid:
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                proc.wait(timeout=1)
        done = os.times()
        return {
            "wall_s": (perf_counter_ns() - origin) / 1e9,
            "cpu_s": done.children_user + done.children_system - before.children_user - before.children_system,
            "supervisor_cpu_s": process_time(),
        }
