from __future__ import annotations

import fcntl
import json
import os
import resource
import signal
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from scripts.decode_live_asr_encoder_cache.continuation import RESERVE, StatusGuard

from . import guard as original

protected = original.protected
HERE = original.HERE / "continuation"
WINDOW = HERE / "test_window.json"


class Status(StatusGuard):
    def __init__(self, reservation, receipt):
        self.reservation = reservation
        super().__init__({"free_inactive_gib": [9]}, reservation.end, receipt)

    def check(self):
        guard = self.reservation
        guard.check(launch=True)
        children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        current = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        self.record["samples"] += 1
        peak = max(self.record["status_peak_bytes"], children)
        self.record["combined_peak_bytes"] = max(self.record["combined_peak_bytes"], current + peak)
        guard.rss = max(guard.rss, self.record["combined_peak_bytes"] / 2**20)
        if guard.rss >= guard.cap:
            raise SystemExit("Combined status memory cap")


def verify():
    grant = original.read(WINDOW)
    if (original.sha(WINDOW) != os.environ["SYNTHESIS_V11_WINDOW"]
            or grant["registration"] != original.seal()
            or grant["source"] != original.sha(Path(__file__))
            or grant["stage"] != "test" or RESERVE != 32 * 2**20):
        raise SystemExit("Changed continuation")
    for name, expected in grant["pins"].items():
        if original.sha(original.ROOT / name) != expected:
            raise SystemExit("Changed preflight or status source")
    prior = original.read(original.HERE / "test.json")
    if (not prior["failure"].startswith("PermissionError:")
            or [(row["task"], row["status"]) for row in prior["commands"]] != [("accounts", -9)]):
        raise SystemExit("Unexpected earlier attempt")
    start, end = (datetime.fromisoformat(grant[k]) for k in ("start", "end"))
    if (not start <= protected.utc() < end or (end - start).total_seconds() > 60
            or os.getpriority(os.PRIO_PROCESS, 0) != 19 or not sys.flags.no_site):
        raise SystemExit("Outside the one approved test continuation")
    return start, end, 200


def run():
    bounds = verify()
    record = dict(
        stage="test", start=protected.utc().isoformat(), registration=original.seal(),
        window=original.sha(WINDOW), failure=None, status_guard={},
    )
    protected.write(HERE / "test_start.json", record)
    guard = None
    try:
        with patch.object(protected, "bounds", return_value=bounds):
            guard = protected.Reservation("test")
        guard.check(launch=True)
        Status(guard, record["status_guard"]).status()
        guard.preflight()
        guard.command("test", [
            sys.executable, "-B", "-S", "-m", "unittest", "discover", "-s", "tests",
            "-p", "test_synthesis_first_audio_v11.py", "-v",
        ])
        verify()
        guard.check()
    except BaseException as exc:
        record["failure"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if guard is not None:
            record.update(guard.receipt())
        record["released"] = protected.utc().isoformat()
        protected.write(HERE / "test.json", record)
        print("V11 continuation release", json.dumps(record), flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, original.stop)
    with (original.ROOT / "experiments/decode/live_asr/implementation.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
