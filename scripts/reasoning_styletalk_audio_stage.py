from __future__ import annotations

import argparse
import fcntl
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

from scripts.reasoning_direct_store import ROOT, file_hash, require, save, timestamp
from scripts.reasoning_styletalk_audio import WORK, frozen, inventory
from scripts.reasoning_styletalk_stage import Guard, code, window


def worker(folder, config, prior):
    parent = os.environ.get("STYLETALK_TRAIN")
    require(parent == str(os.getppid()), "supervisor")
    start, stop = window(config["schema"])
    require(start <= time.time() < stop, "window")
    try:
        sys.path.insert(0, str(ROOT / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_styletalk_audio")
        tests = unittest.TextTestRunner().run(suite)
        require(tests.testsRun and tests.wasSuccessful() and not tests.skipped, "tests")
        save(folder / "tests.json", {"passed": tests.testsRun})
        require(parent == str(os.getppid()) and stop - time.time() >= 30, "remaining")
        save(folder / "inventory.json", inventory(config, prior, folder))
        return 0
    except Exception as exc:
        save(folder / "failure.json", {"utc": timestamp(), "reason": code(exc)})
        return 1


class AudioGuard(Guard):
    def execute(self, folder):
        from guard_spoken_reasoning import THREAD_LIMITS

        env = {k: os.environ[k] for k in ("LANG", "LC_ALL", "PATH", "TZ") if k in os.environ}
        env.update(dict.fromkeys(THREAD_LIMITS, "1"))
        env.update(STYLETALK_TRAIN=str(os.getpid()), TMPDIR=str(folder))
        command = [sys.executable, "-B", "-S", "-u", __file__, *sys.argv[1:], "--child", folder.name]
        self.stop -= self.limits["cleanup_seconds"]
        while time.monotonic() - self.start < self.limits["stable_preflight_seconds"]:
            self.check(launch=True)
            time.sleep(0.05)
        self.check(launch=True)
        require(self.stop - time.monotonic() >= 30, "remaining")
        with (folder / "tests.log").open("xb") as stderr:
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=stderr, start_new_session=True)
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
                    proc.wait(timeout=0.025)
                except subprocess.TimeoutExpired:
                    pass
            self.check(child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            require(proc.returncode == 0, "worker_failed")
            self.log.update(tests=file_hash(folder / "tests.json"), inventory=file_hash(folder / "inventory.json"))
            self.log["ok"] = True
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=2)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--child")
    args = parser.parse_args()
    require(re.fullmatch("[a-f0-9]{40}", args.freeze), "freeze")
    config, prior = frozen(args.pin)
    start, stop = window(config["schema"])
    require(start <= time.time() < stop, "window")
    require(WORK.resolve() == WORK, "unsafe_output")
    if args.child:
        require(re.fullmatch(r"\d{8}T\d{12}Z", args.child), "folder")
        return worker(WORK / args.child, config, prior)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (WORK / "guard.lock").open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = WORK / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir()
        return AudioGuard(config, args.pin, args.freeze).run(folder)


if __name__ == "__main__":
    raise SystemExit(main())
