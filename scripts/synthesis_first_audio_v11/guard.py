from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from unittest.mock import patch

from scripts.synthesis_first_audio_v8 import guard as protected

ROOT = protected.ROOT
HERE = ROOT / "experiments/synthesis/first_audio_v11"
SPEC = HERE / "spec.json"
REGISTRATION = HERE / "registration.json"
PACKAGE = "scripts.synthesis_first_audio_v11"
SPEC_HASH = "20d5c2b14b357d04478f33f9dc75d1befe5ac5806c4cc6d67a7f26c36572f905"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def seal():
    digest = sha(REGISTRATION)
    if digest != os.environ.get("SYNTHESIS_V11_REGISTRATION") or sha(SPEC) != SPEC_HASH:
        raise SystemExit("Missing approved registration")
    plan = read(SPEC)
    registration = read(REGISTRATION)
    if registration["spec"] != SPEC_HASH:
        raise SystemExit("Registration mismatch")
    for name, expected in (plan["pins"] | registration["sources"]).items():
        if sha(ROOT / name) != expected:
            raise SystemExit("Changed registered source " + name)
    return digest


def window(stage):
    guards = read(SPEC)["guards"]
    if stage not in guards["max_seconds"]:
        raise ValueError("Unknown V11 stage")
    grant = read(HERE / (stage + "_window.json"))
    start, end = (datetime.fromisoformat(grant[k]) for k in ("start", "end"))
    if (grant["stage"] != stage or grant["registration"] != sha(REGISTRATION)
            or any(t.tzinfo != timezone.utc for t in (start, end))
            or not 0 < (end - start).total_seconds() <= guards["max_seconds"][stage]):
        raise ValueError("Invalid V11 window")
    return start, end, guards["cap_mib"]


def require_worker(stage):
    start, end, _ = window(stage)
    if (not start <= protected.utc() < end
            or os.environ.get("SYNTHESIS_V11_PARENT") != str(os.getppid())
            or os.getpgrp() != os.getpid() or os.getpriority(os.PRIO_PROCESS, 0) != 19
            or any(os.environ.get(k) != "1" for k in protected.THREAD_LIMITS)
            or not sys.flags.no_site or os.environ.get("HF_HUB_OFFLINE") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or (HERE / f"{stage}.json").exists()
            or read(HERE / f"{stage}_start.json")["registration"] != seal()):
        raise SystemExit("V11 requires an authorized, offline worker")


def accounts(stage):
    require_worker(stage)
    raw = subprocess.run(
        ["colab-pool", "status"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
        check=True, timeout=12,
    ).stdout
    for prefix in ("  mac ", "  vm ", "  Memory"):
        row = next((s for s in raw.splitlines() if s.startswith(prefix)), None)
        if not row:
            raise SystemExit("Missing account or memory status")
        print("|".join(row.split("|")[:2]), flush=True)


def replay():
    from .archive import screen

    require_worker("replay")
    grant = read(HERE / "replay_window.json")
    identity = read(SPEC)["input"]
    archive = ROOT / identity["artifact"]["allowed_path"]
    if (archive.resolve(strict=True) != archive or archive.stat().st_size > 8 * 1024 * 1024
            or not archive.is_file()):
        raise SystemExit("Invalid development receipt")
    raw = archive.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != grant["archive_sha256"]:
        raise SystemExit("Changed development receipt")
    result = screen(json.loads(raw), identity)
    require_worker("replay")
    protected.write(HERE / "pending.json", result | {"archive_sha256": digest, "registration": seal()})


def execute(stage):
    start, end, _ = window(stage)
    now = protected.utc()
    if (not start <= now < end or (HERE / f"{stage}.json").exists()
            or os.getpriority(os.PRIO_PROCESS, 0) != 19 or not sys.flags.no_site):
        raise SystemExit("Outside the V11 slot, repeated run or incorrect priority")
    record = dict(stage=stage, start=now.isoformat(), registration=seal(), failure=None)
    protected.write(HERE / f"{stage}_start.json", record)
    guard = None
    try:
        if stage == "replay":
            tests = read(HERE / "test.json")
            if (tests["registration"] != record["registration"] or tests["failure"] is not None
                    or [c["task"] for c in tests["commands"]] != ["accounts", "test"]
                    or any(c["status"] for c in tests["commands"])
                    or any((HERE / p).exists() for p in ("result.json", "pending.json"))):
                raise SystemExit("Require passed registered tests and no prior replay")
        with patch.object(protected, "bounds", window):
            guard = protected.Reservation(stage)
        guard.env["SYNTHESIS_V11_PARENT"] = str(os.getpid())
        guard.preflight()
        base = [sys.executable, "-B", "-S", "-m"]
        guard.command("accounts", [*base, PACKAGE + ".guard", "accounts", stage])
        guard.check(launch=True)
        if stage == "test":
            guard.command("test", [
                *base, "unittest", "discover", "-s", "tests", "-p", "test_synthesis_first_audio_v11.py", "-v",
            ])
        else:
            guard.command("replay", [*base, PACKAGE + ".guard", "screen"])
        if seal() != record["registration"]:
            raise SystemExit("Changed registration")
        guard.check()
        if stage == "replay":
            pending = HERE / "pending.json"
            record["result"] = sha(pending)
            pending.rename(HERE / "result.json")
    except BaseException as exc:
        record["failure"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if guard is not None:
            record.update(guard.receipt())
        record["released"] = protected.utc().isoformat()
        protected.write(HERE / f"{stage}.json", record)
        print("V11 release", json.dumps(record), flush=True)


def stop(number, frame):
    raise SystemExit("Interrupted reservation")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    if sys.argv[1] == "accounts":
        accounts(sys.argv[2])
    elif sys.argv[1] == "screen":
        replay()
    else:
        with (ROOT / "experiments/decode/live_asr/implementation.json").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(sys.argv[1])
