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
from time import monotonic, perf_counter_ns

import decode_live_asr_panel as panel
import decode_live_asr_study as first
from spoken_reasoning import digest, write_json

from .. import study
from ..cpu import capture
from ..cpu import run as pilot_run
from ..cpu.guarded.run import counters, reference
from ..recovery import policy
from . import design as d
from . import native, report

MODULE = "decode_live_asr_gamma.efficient.run"


class Guard(policy.Guard):
    def __init__(self):
        super().__init__()
        self.backed, self.initial = reference()
        self.minimum = self.backed
        self.outs = self.initial
        self.stable = 0
        self.samples = 0

    def observe(self, peak=0):
        reason = super().observe(peak)
        self.backed, self.outs = counters(self.slot.memory.stats)
        if not self.samples:
            self.first = monotonic()
            if abs(self.minimum - self.backed) > 0.25:
                return "kernel_counter_mismatch"
        self.samples += 1
        self.minimum = min(self.backed, self.minimum)
        if reason:
            return reason
        if self.slot.minimum_gb < d.GUARD["available_gib"]:
            return "headroom"
        if self.outs - self.initial != d.GUARD["new_swapouts"]:
            return "swapouts"
        if not self.stable and self.growth > d.GUARD["preflight_growth_mib"]:
            return "unstable_swap"
        phase = "running" if self.stable else "launch"
        if self.minimum < d.GUARD[phase + "_file_backed_gib"]:
            return "file_backed"
        return None

    def start(self):
        super().start()
        self.stable = monotonic() - self.first
        if self.stable < d.GUARD["stable_s"]:
            raise SystemExit("Incomplete stability check")

    def require(self):
        super().require()
        if self.backed < d.GUARD["launch_file_backed_gib"]:
            raise SystemExit("Insufficient file-backed headroom before launch")
        self.launch = self.backed

    def record(self):
        if not self.samples:
            return {}
        return {
            "samples": self.samples,
            "stable_s": self.stable,
            "available_gib": self.slot.minimum_gb,
            "min_free_mib": self.slot.minimum_swap_mib,
            "pressure": self.max_level,
            "growth_mib": self.growth,
            "min_file_backed_gib": self.minimum,
            "launch_file_backed_gib": getattr(self, "launch", self.backed),
            "initial_swapouts": self.initial,
            "swapouts": self.outs,
        }


def child(action, block, arm):
    if os.environ.get(first.PREFIX + "PARENT") != str(os.getppid()) or os.getpgrp() != os.getpid():
        raise SystemExit("Expected an isolated, guarded child")
    d.slot()
    if action == "compile":
        try:
            native.build()
        except subprocess.CalledProcessError as exc:
            if exc.stdout:
                print(exc.stdout[-2000:], file=sys.stderr)
            raise
        return
    d.home()
    root = native.select(arm, panel.assets.API)
    capture.worker(block, "control")
    path = Path(os.environ[first.PREFIX + "RESULT"])
    write_json(path, panel.read(path) | {"runtime": native.loaded(arm, root)})


def supervise(guard, destination, block, arm):
    guard.require()
    building = arm == "compile"
    action = "compile" if building else "worker"
    env = pilot_run.environment("control", destination)
    env.pop(native.SETTING, None)
    command = [sys.executable, "-B", "-u", "-m", MODULE, action, str(block), arm]
    tree = first.Tree()
    prior = os.times()
    begin = datetime.now(UTC)
    start = perf_counter_ns()
    env[first.PREFIX + "ORIGIN"] = str(start)
    proc = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        while True:
            try:
                proc.wait(timeout=0.04)
            except subprocess.TimeoutExpired:
                try:
                    tree.update(proc.pid)
                except OSError:
                    if proc.poll() is None:
                        raise
            parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            reason = guard.observe(tree.bound + parent)
            if reason or proc.returncode is not None:
                break
    finally:
        if proc.poll() is None or proc.returncode:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3)
    after = os.times()
    return {
        "arm": arm, "block": block, "start": begin.isoformat(), "deadline": guard.end.isoformat(),
        "elapsed_s": (perf_counter_ns() - start) / 1e9,
        "reaped_cpu_s": after.children_user + after.children_system - prior.children_user - prior.children_system,
        "status": proc.returncode, "stop": reason, "supervisor_bytes": parent,
        **tree.values(), "resource": guard.record(),
    }


def launch(guard, path, block, arm):
    marker = path.with_suffix(".interrupted.json")
    raw = path.with_suffix(".worker.json")
    if any(p.exists() for p in (path, marker, raw)):
        raise FileExistsError("Refusing to repeat an attempted worker")
    panel.freeze(marker, {"arm": arm, "block": block, "stop": "incomplete"})
    log = supervise(guard, raw, block, arm)
    write_json(marker, log)
    if log["status"] or log["stop"]:
        raise SystemExit("Preserving interrupted " + arm)
    report.check_run(log)
    if arm == "compile":
        data = {"build": native.verify_build(), "guard": log}
    else:
        data = panel.read(raw) | {"guard": log, "seal": digest(d.SEAL)}
        report.check_batch(data, panel.read(d.SEAL), block, arm)
    panel.freeze(path, data)
    if raw.exists():
        raw.unlink()
    marker.unlink()


def execute(building):
    d.slot()
    d.sources()
    if building:
        if native.BUILD.exists() or d.SEAL.exists():
            raise FileExistsError("Build already staged")
    else:
        d.home()
        if d.SEAL.exists() or d.RESULT.exists() or (d.ROOT / "batches").exists():
            raise FileExistsError("Retaining all original measurements")
    guard = Guard()
    try:
        guard.start()
        report.check_resource(guard.record(), preflight=True)
        if building:
            launch(guard, native.OUT / "build-run.json", -1, "compile")
            return
        registration = d.registration()
        guard.require()
        report.check_resource(guard.record(), preflight=True)
        report.check_run(registration["build_guard"]["guard"])
        if registration["build_guard"]["build"] != registration["build"]:
            raise ValueError("Changed native build before trial")
        if guard.remaining < sum(budget(i) for i, _ in d.cases()):
            raise SystemExit("Insufficient time for the paired study")
        panel.freeze(d.SEAL, registration | {"preflight": guard.record()})
        for block, arm in d.cases():
            if guard.remaining < budget(block):
                raise SystemExit("Insufficient time for another complete worker")
            launch(guard, d.batch(block, arm), block, arm)
        if registration != d.registration():
            raise ValueError("Registration changed during study")
        panel.freeze(d.RESULT, report.collect())
        report.verify()
    except BaseException as exc:
        failure = native.OUT / (("build" if building else "run") + f"-failure-{perf_counter_ns()}.json")
        write_json(failure, {"time": datetime.now(UTC).isoformat(), "error": str(exc), "guard": guard.record()})
        raise


def budget(block):
    rows = d.pilot.rows(block)
    return sum(r["stop"] - r["start"] for r in rows) / panel.SR + len(rows) + 7


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "run", "check", "worker", "compile"))
    parser.add_argument("block", type=int, nargs="?")
    parser.add_argument("arm", nargs="?")
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, d.GUARD["nice"])
    if args.action in {"compile", "worker"}:
        child(args.action, args.block, args.arm)
    elif args.action == "check":
        report.verify()
    else:
        signal.signal(signal.SIGTERM, study.stop)
        with panel.SEAL.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(args.action == "build")


if __name__ == "__main__":
    main()
