from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import resource
import signal
import subprocess
from contextlib import suppress
from datetime import datetime
from time import monotonic
from types import SimpleNamespace

from scripts.synthesis_fast.guard import Usage
from scripts.synthesis_fourier import guard

from . import __main__ as pilot

START = datetime.fromisoformat("2026-12-28T04:42:30+00:00")
STOP = datetime.fromisoformat("2026-12-28T04:47:50+00:00")
FROZEN = {
    "experiments/synthesis/first_audio_v3/design.json": "9e39049cce9e9beaf458dc47f4a0adca32504ac4",
    "experiments/synthesis/first_audio_v3/halt.json": "88b69dbccd1f49df90b5af6444e878be2192c090",
    "experiments/synthesis/first_audio_v3/preflight.json": "b19fa15a7d14a0d063605ad13ce7aefd69ead806",
    "scripts/synthesis_fast/guard.py": "8a368189b7df034ba0f08cc5cdff9253f90b250e",
    "scripts/synthesis_fourier/guard.py": "0e0b5da10cedc6b0474f65a8d9f7b1a36f60cbb7",
    "scripts/synthesis_first_audio_v3/__main__.py": "427ebd2226f7a717967e96effde3ecab589c3029",
    "scripts/synthesis_first_audio_v3/clocks.py": "aa0b6ced0135c27beb8a988557c55e22c04c8eb3",
    "scripts/synthesis_first_audio_v3/faults.py": "28437cbfab8f2af5c7f0267a4cecdae72943d379",
    "scripts/synthesis_first_audio_v3/measure.py": "7be4a455976935bc419f7da3fb8ac406bf70ceea",
    "scripts/synthesis_first_audio_v3/protocol.py": "617834efc9803b0bc842ae9e9641122ee347b8ae",
    "scripts/synthesis_first_audio_v3/publication.py": "64e4f4eb6a283d9f5166fbd3bd9c5b70ab388037",
    "scripts/synthesis_first_audio_v3/score.py": "c57c2f53b718db21c45984514d0e0b4a3844a7ef",
    "tests/test_synthesis_first_audio_v3.py": "7058496bbf99b63b9f6b94aa613c82b0b978f6d4",
}


def exited(pid, child):
    if pid == os.getpid():
        return False
    if pid == child.pid:
        return child.poll() is not None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def status_memory(machine, child, exits):
    pids = (ctypes.c_int * 64)()
    if machine.lib.proc_listpgrppids(child.pid, pids, ctypes.sizeof(pids)) < 0 or pids[-1]:
        raise OSError("Cannot enumerate status helper processes")
    rss = physical = 0
    for pid in {child.pid, os.getpid(), *pids} - {0}:
        usage = Usage()
        if machine.lib.proc_pid_rusage(pid, 4, ctypes.byref(usage)):
            code = ctypes.get_errno()
            if code in (errno.EPERM, errno.ESRCH) and exited(pid, child):
                exits.append(dict(errno=code, direct=pid == child.pid))
                continue
            raise OSError(code, "Cannot measure live status helper")
        rss += usage.rss
        physical += max(usage.physical, usage.peak_physical)
    return rss / 2**20, physical / 2**20


def verify_status_rule():
    pid = os.getpid() + 1

    def sample(target, version, result):
        if target == pid:
            ctypes.set_errno(errno.EPERM)
            return -1
        return 0

    lib = SimpleNamespace(proc_pid_rusage=sample, proc_listpgrppids=lambda *args: 0)
    machine = SimpleNamespace(lib=lib)
    child = SimpleNamespace(pid=pid, poll=lambda: None)
    events = []
    try:
        status_memory(machine, child, events)
    except PermissionError:
        pass
    else:
        raise RuntimeError("Sampling a live helper must fail closed")
    child.poll = lambda: 0
    status_memory(machine, child, events)
    if events != [dict(errno=errno.EPERM, direct=True)]:
        raise RuntimeError("Missing helper exit confirmation")


class StatusGuard(guard.Guard):
    def command(self, kind, arguments, env=None, capture=False):
        if kind != "pool" or self.ready:
            return super().command(kind, arguments, env=env, capture=capture)
        if arguments != ["colab-pool", "status"] or env is not None or not capture:
            raise ValueError("Expected a preflight account check")
        verify_status_rule()
        self.check(launch=True)
        start = monotonic()
        self.status_exits = []
        child = subprocess.Popen(arguments, cwd=pilot.ROOT, start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
        peak = physical_peak = 0
        try:
            while child.poll() is None:
                rss, physical = status_memory(self.machine, child, self.status_exits)
                peak, physical_peak = max(peak, rss), max(physical_peak, physical)
                self.peak_rss = max(self.peak_rss, rss)
                self.peak_physical = max(self.peak_physical, physical)
                self.check(max(rss, physical))
                if monotonic() - start > 15:
                    raise SystemExit("Pool status timed out")
                with suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=guard.LIMITS["sample_s"])
            peaks = sum(resource.getrusage(k).ru_maxrss for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
            self.check(peaks / 2**20)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, arguments)
            status = child.stdout.read()
            if not all(any(line.startswith(prefix) for line in status.splitlines())
                       for prefix in ("  mac ", "  vm ", "  Memory")):
                raise SystemExit("Incomplete account status")
            return status
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            child.stdout.close()
            self.history.append(dict(kind=kind, wall_s=monotonic() - start, rss_mib=peak, physical_mib=physical_peak))
            if not self.save.exists() or not json.loads(self.save.read_bytes())["halted"]:
                self.store(False)

    def summary(self):
        return super().summary() | dict(preflight_exited_helpers=self.status_exits, cutoff=STOP.isoformat(),
                                        status_rule_probes=["live_denied", "confirmed_exit"])


def main():
    if __spec__ is None or __spec__.name != pilot.MODULE + ".secondary":
        raise SystemExit("Use the registered secondary module")
    if STOP - START > pilot.STOP - pilot.START:
        raise SystemExit("Secondary window exceeds original")
    for name, expected in FROZEN.items():
        data = (pilot.ROOT / name).read_bytes()
        blob = b"blob %d\0" % len(data) + data
        if hashlib.sha1(blob, usedforsecurity=False).hexdigest() != expected:
            raise SystemExit(f"Changed frozen input: {name}")
    pilot.START, pilot.STOP = START, STOP
    pilot.HALT = pilot.RESULTS / "secondary_halt.json"
    pilot.MODULE = __spec__.name
    guard.Guard = StatusGuard
    pilot.main()


if __name__ == "__main__":
    main()
