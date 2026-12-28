from __future__ import annotations

import fcntl
import json
import os
import signal
import sys
from unittest.mock import patch

from scripts.synthesis_first_audio_v8 import guard as prior

from .study import HERE, ORDER, OUTPUT, PACKAGE, ROOT, digest, read, score, seal, utc, window, write


def stop(signum, frame):
    raise SystemExit("Interrupted reservation")


def execute(stage):
    start, end, _ = window(stage)
    launched = utc()
    if not start <= launched < end or (HERE / f"{stage}.json").exists():
        raise SystemExit("Outside assigned V10 window or duplicate")
    record = dict(stage=stage, start=launched.isoformat(), registration=seal(), failure=None)
    write(HERE / f"{stage}_start.json", record)
    guard = None
    result = None
    try:
        if OUTPUT.exists() or any((HERE / f"{name}.json").exists() for name in ("result", "accounts")):
            raise SystemExit("No retries")
        with patch.object(prior, "bounds", window):
            guard = prior.Reservation(stage)
        guard.preflight()
        if stage == "synthetic":
            guard.python(stage, "unittest", "discover", "-s", "tests", "-p", "test_synthesis_first_audio_v10.py", "-v")
        else:
            synthetic = read(HERE / "synthetic.json")
            if (synthetic["failure"] or synthetic["registration"] != record["registration"]
                    or len(synthetic["commands"]) != 1 or synthetic["commands"][0]["status"] != 0):
                raise SystemExit("Missing identical successful synthetic gate")
            record["synthetic"] = digest(HERE / "synthetic.json")
            with patch.object(prior, "HERE", HERE):
                prior.accounts(end)
            guard.check(launch=True)
            OUTPUT.mkdir(mode=0o700)
            home = (ROOT / "out/decode/isolated_asr_home_55b601ea").resolve(strict=True)
            guard.env.update(
                HOME=str(home), HF_HOME=str(home / ".cache/huggingface"), SYNTHESIS_V10_PARENT=str(os.getpid()),
                SYNTHESIS_V10_MASK=os.urandom(32).hex(), PYTHONPATH="src:scripts:.",
            )
            for name in ("MOONSHINE_ORT_SINGLE_THREAD", "ADAPTIVE_ASR_SESSION"):
                guard.env.pop(name, None)
            for i, (block, arm) in enumerate(ORDER):
                guard.check(launch=True)
                if (end - utc()).total_seconds() < 90:
                    raise SystemExit("Insufficient time for a complete stock worker")
                guard.python(f"{block}_{arm}", PACKAGE + ".observe", i)
            result = score()
        if seal() != record["registration"]:
            raise SystemExit("Registered files changed")
        guard.check()
        if result is not None:
            write(HERE / "result.json", result)
            record["result"] = digest(HERE / "result.json")
    except BaseException as exc:
        record["failure"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if guard is not None:
            record.update(guard.receipt())
        record["released"] = utc().isoformat()
        write(HERE / f"{stage}.json", record)
        print("V10 release", json.dumps(record), flush=True)
    if result is not None:
        print("V10 passive", result["decision"], result["window_reasons"], result["opportunity_ms"], flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    with (ROOT / "experiments/decode/live_asr/implementation.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(sys.argv[1])
