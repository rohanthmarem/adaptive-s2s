from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from contextlib import suppress
from time import monotonic

from scripts.synthesis_fast.guard import Darwin, THREAD_LIMITS
from scripts.synthesis_first_audio_v6.guard import Thermal
from scripts.synthesis_first_audio_v8.guard import Reservation as PreviousReservation

from .study import HERE, LOCK, OUTPUT, PACKAGE, RESULT, ROOT, ROWS, WORKERS, measure, seal, utc, window, write


def accounts(end):
    start = utc()
    record = dict(start=start.isoformat(), valid=False, status=None)
    try:
        with subprocess.Popen(["colab-pool", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              start_new_session=True, text=True, cwd=ROOT) as process:
            try:
                raw, _ = process.communicate(timeout=min(15, (end - start).total_seconds() - 0.5))
            finally:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                record["status"] = process.returncode
        if process.returncode:
            raise SystemExit("Account status failed")
        for prefix in ("  mac ", "  vm ", "  Memory"):
            row = next((line for line in raw.splitlines() if line.startswith(prefix)), None)
            if row is None:
                raise SystemExit("Missing account or memory status")
            print("|".join(row.split("|")[:2]), flush=True)
        record["valid"] = True
    finally:
        write(HERE / "accounts.json", record | dict(finish=utc().isoformat()))


class Reservation(PreviousReservation):
    def __init__(self, stage):
        self.stage = stage
        self.started = utc()
        start, self.end, self.cap = window(stage)
        if not start <= self.started < self.end:
            raise SystemExit("V9 window expired")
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
            SYNTHESIS_V9_PARENT=str(os.getpid()), SYNTHESIS_V9_STAGE=stage,
        )
        self.env.pop("INKLING_KOKORO_CPU", None)


def run(stage):
    if stage not in ("green", "measure"):
        raise ValueError("Unregistered V9 stage")
    start, end, _ = window(stage)
    started = utc()
    receipt = HERE / (stage + ".json")
    if not start <= started < end or receipt.exists():
        raise SystemExit("V9 outside its slot or already attempted")
    record = dict(stage=stage, start=started.isoformat(), failure=None)
    write(HERE / (stage + "_start.json"), record)
    session = None
    try:
        if any(path.exists() for path in (ROWS, WORKERS, RESULT, LOCK, OUTPUT, HERE / "accounts.json")):
            raise SystemExit("V9 cannot be restarted")
        if stage == "measure":
            accounts(end)
        session = Reservation(stage)
        session.preflight()
        locked = seal()
        session.check(launch=True)
        if stage == "green":
            session.python("green", "unittest", "discover", "-s", "tests", "-p", "test_synthesis_first_audio_v9.py", "-v")
            session.python("panel", PACKAGE + ".study")
            record["seal"] = locked
        else:
            measure(session, locked)
        if seal() != locked:
            raise ValueError("V9 changed during the reserved run")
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
        print("V9 release", json.dumps(summary | {"commands": len(record.get("commands", []))}), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
