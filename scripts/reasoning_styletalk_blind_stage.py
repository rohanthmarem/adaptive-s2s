from __future__ import annotations

import argparse
import os
import re
import resource
import signal
import subprocess
import sys
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.reasoning_direct_store import ROOT, digest, file_hash, read, require, save, timestamp
from scripts.reasoning_styletalk_blind import (
    BLIND, CUSTODY_PIN, FIT_SHA256, OUTPUT, RECOVERY_LOCK, release, run_blind,
)
from scripts.reasoning_styletalk_fit_recovery import verified as recovery
from scripts.reasoning_styletalk_stage import Guard, code, window

BASE = ROOT / "experiments/reasoning/styletalk"
CHECKS = OUTPUT.with_name("blind_checks")
SOURCES = {
    "scripts/reasoning_styletalk_blind.py",
    "scripts/reasoning_styletalk_blind_stage.py",
    "scripts/v6_style_handoff.py",
    "tests/test_reasoning_styletalk_blind.py",
}


def verify(phase, pin):
    plan = BASE / ("blind_" + phase + "_lock.json")
    require(plan.resolve() == plan and file_hash(plan) == pin, "lock_pin")
    config = read(plan)
    require(config["phase"] == phase and config["tests"] == 10, "phase")
    require(config["recovery"] == RECOVERY_LOCK and config["fit"] == FIT_SHA256, "fit_pin")
    recovery(RECOVERY_LOCK)
    require(set(config["files"]) == SOURCES, "code_scope")
    for name, expected in config["files"].items():
        path = ROOT / name
        require(path.resolve() == path and file_hash(path) == expected, "changed_source")
    if phase == "capture":
        require(config["custody"] == CUSTODY_PIN and config["blind"] == release(), "handoff")
        receipt = BASE / "blind_checks.json"
        require(file_hash(receipt) == config["check_receipt"], "check_receipt")
        ready = read(receipt)
        previous = verify("checks", ready["guard"]["pin"])
        require(ready["guard"]["ok"] is True and ready["checks"]["passed"] == config["tests"], "tests")
        require(ready["guard"]["result"] == digest(ready["checks"]) and
                previous["files"] == config["files"], "tested_source")
    return config


def worker(config, folder, args):
    phase = args.phase
    try:
        require(os.environ.get("STYLE_BLIND") == str(os.getppid()), "supervisor")
        if phase == "checks":
            sys.path.insert(0, str(ROOT / "tests"))
            suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_styletalk_blind")
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            require(result.testsRun == config["tests"] and result.wasSuccessful() and not result.skipped, "tests")
            summary = dict(passed=result.testsRun)
        else:
            summary = run_blind(BLIND, folder / "sealed", config["blind"])
            require(file_hash(folder / "sealed/predictions.jsonl") == summary["predictions"], "write")
            require(read(folder / "sealed/summary.json") == summary, "report")
        require(verify(phase, args.pin) == config and os.environ["STYLE_BLIND"] == str(os.getppid()), "provenance")
        save(folder / "result.json", summary | dict(freeze=args.freeze, pin=args.pin, completed=timestamp(),
                                                   status_epoch=args.status_utc))
        return 0
    except Exception as exc:
        save(folder / "failure.json", dict(utc=timestamp(), phase=phase, reason=code(exc)))
        return 1


class CaptureGuard(Guard):
    def execute(self, folder):
        from guard_spoken_reasoning import THREAD_LIMITS

        self.stop = min(self.stop, self.start + self.limits["maximum_seconds"]) - self.limits["cleanup_seconds"]
        env = {k: os.environ[k] for k in ("LANG", "LC_ALL", "PATH", "TZ") if k in os.environ}
        env.update(dict.fromkeys(THREAD_LIMITS, "1"))
        env.update(STYLE_BLIND=str(os.getpid()), TMPDIR=str(folder), PYTHONNOUSERSITE="1", PYTHONHASHSEED="0",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        command = [sys.executable, "-B", "-u", __file__, *sys.argv[1:], "--child", folder.name]
        while time.monotonic() - self.start < self.limits["stable_preflight_seconds"]:
            self.check(launch=True)
            time.sleep(.05)
        self.check(launch=True)
        require(self.stop - time.monotonic() >= self.limits["minimum_remaining"], "remaining")
        with (folder / "worker.log").open("xb") as log:
            proc = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=log, start_new_session=True, cwd=ROOT)
        try:
            while proc.poll() is None:
                try:
                    child = self.peak(proc.pid)
                except OSError:
                    if proc.poll() is not None:
                        break
                    raise
                self.check(child=child)
                try:
                    proc.wait(timeout=.025)
                except subprocess.TimeoutExpired:
                    pass
            self.check(child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            require(proc.returncode == 0, "worker_failed")
            self.log.update(result=file_hash(folder / "result.json"), ok=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=2)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("checks", "capture"))
    parser.add_argument("--pin", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--status-utc", required=True, type=int)
    parser.add_argument("--child")
    args = parser.parse_args()
    require(re.fullmatch("[0-9a-f]{40}", args.freeze), "freeze")
    config = verify(args.phase, args.pin)
    start, stop = window(config["schema"])
    require(start <= args.status_utc <= time.time() < stop, "window")
    root = CHECKS if args.phase == "checks" else OUTPUT
    require(root.resolve() == root and Path.cwd() == ROOT, "work_root")
    if args.child:
        require(re.fullmatch(r"\d{8}T\d{12}Z", args.child), "attempt")
        folder = root / args.child
        require(folder.is_dir() and folder.resolve() == folder, "work_dir")
        return worker(config, folder, args)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    folder = root / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir()
    return CaptureGuard(config, args.pin, args.freeze).run(folder)


if __name__ == "__main__":
    raise SystemExit(main())
