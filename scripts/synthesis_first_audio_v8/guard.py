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

HERE = ROOT / "experiments/synthesis/first_audio_v8"
SPEC = HERE / "spec.json"
PLAN = json.loads(SPEC.read_bytes())
PACKAGE = "scripts.synthesis_first_audio_v8"
OUTPUT = ROOT / "out/synthesis/first_audio_v8"


def bounds(stage):
    windows = PLAN["windows_utc"]
    start, stop, cap = windows[stage]

    def moment(value):
        return datetime.fromisoformat(windows["date"] + "T" + value + "+00:00")

    return moment(start), moment(stop), cap


def accounts(end):
    started = utc()
    record = dict(start=started.isoformat(), valid=False, status=None)
    try:
        with subprocess.Popen(["colab-pool", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              start_new_session=True, text=True, cwd=ROOT) as process:
            try:
                raw, _ = process.communicate(timeout=min(15, (end - started).total_seconds()))
            finally:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                record["status"] = process.returncode
        if process.returncode:
            raise SystemExit("Account status failed")
        for name in ("  mac ", "  vm ", "  Memory"):
            row = next((line for line in raw.splitlines() if line.startswith(name)), None)
            if not row:
                raise SystemExit("Missing account or memory status")
            print("|".join(row.split("|")[:2]), flush=True)
        record["valid"] = True
    finally:
        write(HERE / "accounts.json", record | dict(finish=utc().isoformat()))


class Reservation(Window):
    def __init__(self, stage):
        self.stage = stage
        self.started = utc()
        start, self.end, self.cap = bounds(stage)
        if not start <= self.started < self.end:
            raise SystemExit("V8 reservation expired")
        self.clock = monotonic()
        self.deadline = self.clock + (self.end - self.started).total_seconds() - 0.5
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
            PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{ROOT / 'src'}:{ROOT}:{ROOT / 'scripts'}",
            HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false", ONNX_PROVIDER="CPUExecutionProvider",
            CUDA_VISIBLE_DEVICES="", INKLING_SPEECH="onnx", S2S_FOURIER_PROFILE="0",
            SYNTHESIS_V8_PARENT=str(os.getpid()),
        )
        self.env.pop("INKLING_KOKORO_CPU", None)

    def receipt(self):
        return dict(
            guarded_s=monotonic() - self.clock, commands=self.work, combined_cap_mib=self.cap,
            initial=asdict(self.first), final=asdict(self.last), checks=self.checks,
            maximum_thermal_state=self.hottest, peak_rss_mib=self.rss, peak_physical_mib=self.peak,
            minimum_available_gib=self.available, swap_growth_mib=self.growth,
            swapouts=self.last.swapouts - self.first.swapouts,
        )


def run(stage):
    if stage not in ("red", "green", "measure"):
        raise ValueError("Unknown V8 stage")
    start, end, _ = bounds(stage)
    started = utc()
    receipt = HERE / (stage + ".json")
    if not start <= started < end or receipt.exists():
        raise SystemExit("Outside the V8 slot or already attempted")
    write(HERE / (stage + "_start.json"), dict(stage=stage, start=started.isoformat()))
    record = dict(stage=stage, start=started.isoformat(), failure=None)
    session = None
    try:
        if stage == "measure":
            if (HERE / "accounts.json").exists() or OUTPUT.exists() or (HERE / "lock.json").exists():
                raise SystemExit("V8 cannot be restarted")
            accounts(end)
        session = Reservation(stage)
        session.preflight()
        if stage == "measure":
            from .study import measure

            measure(session)
        else:
            try:
                session.python(stage, "unittest", "discover", "-s", "tests", "-p", "test_synthesis_first_audio_v8.py", "-v")
            except SystemExit as exc:
                if stage != "red" or str(exc) != "Failed red (1)":
                    raise
                record.update(expected_red=True)
            if stage == "green":
                from .study import seal

                session.python("panel", PACKAGE + ".traces")
                record["seal"] = seal()
        session.check()
    except BaseException as error:
        record["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if session is not None:
            record.update(session.receipt())
        record.update(released=utc().isoformat())
        write(receipt, record)
        summary = {key: value for key, value in record.items() if key not in ("commands", "seal")}
        print("V8 release", json.dumps(summary | {"commands": len(record.get("commands", []))}), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
