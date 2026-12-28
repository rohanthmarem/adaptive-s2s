from __future__ import annotations

import os
import resource
import signal
import subprocess
import sys
from contextlib import suppress
from dataclasses import asdict
from datetime import datetime, timezone
from time import monotonic

from scripts.synthesis_fast.guard import THREAD_LIMITS, Darwin

from .protocol import CELLS, JOB, PREDICTIONS, PROXIES, RESULT, ROOT, SEAL, SPEC, fingerprint, write

SETTINGS = SPEC["run"]
BEGIN, END = map(datetime.fromisoformat, SETTINGS["utc"])
PROGRAM = "scripts.synthesis_first_audio_v5"
STAGES = {
    "scoped_tests": ("unittest", "discover", "-s", "tests", "-p", "test_synthesis_interruption_v[45].py", "-v"),
    "seal_predictions": (PROGRAM + ".protocol",),
    "infer": (PROGRAM + ".align",),
    "score": (PROGRAM + ".score",),
}


def utc():
    return datetime.now(timezone.utc)


def cpu():
    return sum(
        value.ru_utime + value.ru_stime
        for value in (resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN))
    )


class Guard:
    def __init__(self):
        self.started = monotonic()
        self.launched = utc()
        if not BEGIN <= self.launched < END:
            raise SystemExit("Outside the approved V5 window")
        self.device = Darwin()
        self.initial = self.last = self.device.sample()
        self.minimum = self.last.available_gib
        self.pressures = {self.last.pressure}
        self.low_swap = self.last.swap_used_mib
        self.swap_growth = 0.0
        self.peak = 0.0
        self.samples = 0
        self.cpu_start = cpu()
        self.stages = {}

    def check(self, job=None):
        self.samples += 1
        self.last = self.device.sample()
        self.minimum = min(self.minimum, self.last.available_gib)
        self.pressures.add(self.last.pressure)
        self.swap_growth = max(self.swap_growth, self.last.swap_used_mib - self.low_swap)
        self.low_swap = min(self.low_swap, self.last.swap_used_mib)
        combined = sum(
            resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ) / 2**20
        self.peak = max(self.peak, combined)
        if job is not None and job.poll() is None:
            try:
                self.peak = max(self.peak, *self.device.memory(job.pid))
            except OSError:
                if job.poll() is None:
                    raise
        if monotonic() - self.started >= SETTINGS["seconds"] or utc() >= END:
            raise SystemExit("Deadline")
        if self.pressures != {SETTINGS["pressure"]} or self.minimum < SETTINGS["minimum_available_gib"]:
            raise SystemExit("Memory pressure or headroom")
        if self.peak >= SETTINGS["max_combined_mib"]:
            raise SystemExit("Combined memory cap")
        if self.last.swapouts != self.initial.swapouts or self.swap_growth > SETTINGS["swap_growth_mib"]:
            raise SystemExit("Swap change")

    def run(self, name):
        env = os.environ | dict.fromkeys(THREAD_LIMITS, "1") | dict(
            PYTHONPATH=f"{ROOT / 'src'}:{ROOT}", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false", ONNX_PROVIDER="CPUExecutionProvider",
            CUDA_VISIBLE_DEVICES="", INKLING_SPEECH="onnx", SYNTHESIS_V5_PARENT=str(os.getpid()),
        )
        self.check()
        command = [sys.executable, "-B", "-m", *STAGES[name]]
        started, before = monotonic(), cpu()
        job = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True, stdin=subprocess.DEVNULL)
        try:
            while True:
                self.check(job)
                try:
                    code = job.wait(timeout=0.025)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if job.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(job.pid, signal.SIGKILL)
                job.wait()
        self.check()
        self.stages[name] = dict(status=code, wall_s=monotonic() - started, cpu_s=cpu() - before)
        if code:
            raise SystemExit(f"Failed stage {name}")
        if name == "seal_predictions":
            self.stages[name]["seal"] = fingerprint(SEAL)
        if SEAL.exists() and fingerprint(SEAL) != self.stages["seal_predictions"]["seal"]:
            raise SystemExit("Sealed predictions changed")

    def record(self, completed):
        return dict(
            completed=completed, started_utc=self.launched.isoformat(), released_utc=utc().isoformat(),
            guard_samples=self.samples, initial=asdict(self.initial), final=asdict(self.last),
            pressure_levels=sorted(self.pressures), maximum_swap_growth_mib=self.swap_growth,
            swapouts=self.last.swapouts - self.initial.swapouts,
            minimum_available_gib=self.minimum, peak_combined_mib=self.peak,
            elapsed_s=monotonic() - self.started, cpu_s=cpu() - self.cpu_start,
            stages=self.stages, receipt=fingerprint(RESULT) if completed else None,
        )


def main():
    if any(p.exists() for p in (JOB, PREDICTIONS, SEAL, PROXIES, RESULT, CELLS)):
        raise SystemExit("Existing V5 artifacts retained")
    guard = Guard()
    complete = False
    try:
        guard.check()
        print("V5 start", guard.launched, guard.initial, flush=True)
        for stage in SETTINGS["stages"]:
            guard.run(stage)
        guard.check()
        complete = True
    finally:
        report = guard.record(complete)
        write(JOB, report)
        print("V5 release", report, flush=True)


if __name__ == "__main__":
    main()
