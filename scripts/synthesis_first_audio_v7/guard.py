from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from contextlib import suppress
from dataclasses import asdict
from datetime import datetime
from time import monotonic

from scripts.synthesis_fast.guard import Darwin, ROOT, THREAD_LIMITS
from scripts.synthesis_first_audio_v6.guard import Thermal, Window, utc, write

HERE = ROOT / "experiments/synthesis/first_audio_v7"
SPEC = HERE / "spec.json"
PLAN = json.loads(SPEC.read_bytes())
PACKAGE = "scripts.synthesis_first_audio_v7"
OUTPUT = ROOT / "out/synthesis/first_audio_v7"


def bounds(stage):
    windows = PLAN["windows_utc"]
    start, stop, cap = windows[stage]

    def moment(value):
        return datetime.fromisoformat(windows["date"] + "T" + value + "+00:00")

    return moment(start), moment(stop), cap


def eligible(stage):
    start, stop, _ = bounds(stage)
    if not start <= utc() < stop or (HERE / (stage + ".json")).exists():
        raise SystemExit("V7 slot unavailable or previously attempted")


def accounts():
    eligible("measure")
    path = HERE / "accounts.json"
    if path.exists() or OUTPUT.exists() or (HERE / "lock.json").exists():
        raise SystemExit("V7 attempts are not repeatable")
    now = utc()
    record = dict(start=now.isoformat(), status=None, valid=False)
    try:
        with subprocess.Popen(["colab-pool", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              start_new_session=True, text=True, cwd=ROOT) as process:
            try:
                raw, _ = process.communicate(timeout=min(15, (bounds("measure")[1] - now).total_seconds()))
            finally:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                record["status"] = process.returncode
        if process.returncode:
            raise SystemExit("Account probe failed")
        for name in ("  mac ", "  vm ", "  Memory"):
            line = next((line for line in raw.splitlines() if line.startswith(name)), None)
            if not line:
                raise SystemExit("Missing account or memory status")
            print("|".join(line.split("|")[:2]), flush=True)
        record["valid"] = True
    finally:
        write(path, record | {"finish": utc().isoformat()})


class Reservation(Window):
    def __init__(self, stage):
        eligible(stage)
        self.stage = stage
        self.started = utc()
        _, self.end, self.cap = bounds(stage)
        self.clock = monotonic()
        self.deadline = self.clock + (self.end - self.started).total_seconds() - 0.5
        self.path = HERE / (stage + ".json")
        self.device = Darwin()
        self.first = self.last = self.device.sample()
        self.thermal = Thermal()
        self.hottest = self.thermal()
        self.low = self.first.swap_used_mib
        self.available = self.first.available_gib
        self.peak = self.growth = self.rss = 0.0
        self.checks = 0
        self.work = []
        self.env = os.environ | dict.fromkeys(THREAD_LIMITS, "1") | dict(
            PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{ROOT / 'src'}:{ROOT}",
            HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false", ONNX_PROVIDER="CPUExecutionProvider",
            CUDA_VISIBLE_DEVICES="", INKLING_SPEECH="onnx", S2S_FOURIER_PROFILE="0",
            SYNTHESIS_V7_PARENT=str(os.getpid()),
        )
        self.env.pop("INKLING_KOKORO_CPU", None)

    def finish(self, failure):
        record = dict(
            stage=self.stage, start=self.started.isoformat(), released=utc().isoformat(),
            elapsed_s=monotonic() - self.clock, failure=failure, commands=self.work,
            initial=asdict(self.first), final=asdict(self.last), checks=self.checks,
            maximum_thermal_state=self.hottest, peak_rss_mib=self.rss, peak_physical_mib=self.peak,
            combined_cap_mib=self.cap, minimum_available_gib=self.available,
            swap_growth_mib=self.growth, swapouts=self.last.swapouts - self.first.swapouts,
        )
        write(self.path, record)
        print("V7 release", json.dumps(record | {"commands": len(self.work)}), flush=True)


def run(stage):
    eligible(stage)
    if stage == "measure":
        accounts()
    session = Reservation(stage)
    failure = None
    try:
        session.preflight()
        if stage == "measure":
            from .study import measure

            measure(session)
        else:
            session.python(stage, "unittest", "discover", "-s", "tests", "-p", "test_synthesis_first_audio_v7.py", "-v")
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        session.finish(failure)


if __name__ == "__main__":
    run(sys.argv[1])
