import argparse
import io
import json
import os
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts import reasoning_echo as echo
from scripts.reasoning_requests_guard import Guard, THREAD_LIMITS, supervise

WINDOW = ["2026-12-28T11:46:15Z", "2026-12-28T11:49:15Z"]
LIMITS = {
    "window_utc": WINDOW, "minimum_gib": {"launch": 9, "live": 9}, "pressure": 1,
    "combined_mib": 250, "swap_growth_mib": 0, "swapouts": 0, "stable_seconds": 5,
    "wall_seconds": 120, "threads": 1,
}
PRIOR = echo.WORK / "acquisition_v1"
FOLDER = echo.WORK / "listings_v1"


def validate_plan(pin):
    raw = echo.PLAN.with_name("recovery.json").read_bytes()
    echo.check(echo.git_blob(raw) == pin, "protocol")
    plan = echo.parse(raw)
    echo.check(plan["repo"] == echo.REPO and plan["revision"] == echo.REV, "repository")
    echo.check(plan["sources"] == list(echo.COUNTS) and plan["expected"] == list(echo.COUNTS.values()), "counts")
    echo.check(plan["files"] == [echo.source_path(s) for s in echo.COUNTS], "files")
    echo.check(plan["schema"] == LIMITS, "limits")
    for name, oid in plan["source_git_blobs"].items():
        path = ROOT / name
        echo.check(path.resolve() == path and echo.git_blob(path.read_bytes()) == oid, "source_changed")
    return plan


def validate_window(clock):
    start, end = (datetime.fromisoformat(value).timestamp() for value in WINDOW)
    echo.check(start <= clock and clock + LIMITS["wall_seconds"] + 3 <= end, "window")


def reason(exc):
    if type(exc) is echo.Stop:
        return str(exc)
    if type(exc) is ValueError and str(exc) in {"window", "pressure", "available", "swap", "memory",
                                                "deadline", "timeout", "subprocess", "worker_group"}:
        return str(exc)
    if isinstance(exc, HTTPError):
        return f"http_{exc.code}"
    return type(exc).__name__


def worker(pin):
    echo.check(os.environ.get("ECHO_SUPERVISOR") == str(os.getppid()), "supervisor")
    echo.check(all(os.environ.get(key) == "1" for key in THREAD_LIMITS), "threads")
    echo.check(sys.flags.no_site and FOLDER.resolve(strict=True) == FOLDER, "isolation")
    echo.check((FOLDER / "begin.json").is_file(), "start")
    plan = validate_plan(pin)
    sys.path.insert(0, str(ROOT / "tests"))
    suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_echo")
    result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    tests = {"ran": result.testsRun, "failed": len(result.failures), "errors": len(result.errors),
             "skipped": len(result.skipped)}
    echo.save(FOLDER / "tests.json", tests)
    if not result.wasSuccessful() or result.skipped or not result.testsRun:
        failed = [test.id().split(".")[-1] for test, _ in result.errors + result.failures]
        return {"ok": False, "reason": "tests", "tests": tests, "failed_tests": failed}
    progress = {}
    try:
        report = echo.recover(FOLDER, echo.fetch, progress, PRIOR, plan["preserve"])
    except Exception as exc:
        return {"ok": False, "reason": reason(exc), "tests": tests, "at": progress}
    return {"ok": True, "tests": tests, "sources": report}


def run(pin, freeze):
    start = time.monotonic()
    validate_window(time.time())
    echo.check(sys.platform == "darwin" and sys.flags.no_site and Path.cwd() == ROOT, "environment")
    echo.check(echo.OID.fullmatch(freeze) and FOLDER.resolve() == FOLDER, "output")
    plan = validate_plan(pin)
    FOLDER.mkdir(mode=0o700, parents=True)
    echo.save(FOLDER / "begin.json", {"pin": pin, "freeze": freeze, "utc": echo.now()})
    log = {"ok": False, "pin": pin, "freeze": freeze}
    try:
        guard = Guard(plan, pin, freeze)
        guard.stop = min(guard.stop, start + LIMITS["wall_seconds"] - 2)
        log = guard.log
        env = dict.fromkeys(THREAD_LIMITS, "1")
        env.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        status = supervise(guard, ["colab-pool", "status", "--json"], os.environ | env, 18)
        echo.check("host" in status and "accounts" in status, "status")
        log.update(status_utc=echo.now(), accounts_checked=len(status["accounts"]))
        del status
        stable = time.monotonic() + LIMITS["stable_seconds"]
        while time.monotonic() < stable:
            guard.check(launch=True)
            time.sleep(.05)
        guard.check(launch=True)
        env.update(ECHO_SUPERVISOR=str(os.getpid()), LC_ALL="C", PYTHONUTF8="1", TMPDIR=str(FOLDER))
        command = [sys.executable, "-B", "-S", __file__, "--pin", pin, "--child"]
        result = supervise(guard, command, env, 100)
        guard.check()
        log.update(result)
        if result["ok"]:
            validate_plan(pin)
            guard.check()
    except Exception as exc:
        log.update(ok=False, reason=reason(exc))
    log.update(utc_end=echo.now(), seconds=round(time.monotonic() - start, 4))
    echo.save(FOLDER / "guard.json", log)
    return log


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", required=True)
    parser.add_argument("--freeze")
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    try:
        result = worker(args.pin) if args.child else run(args.pin, args.freeze)
    except Exception as exc:
        result = {"ok": False, "reason": reason(exc)}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return int(not args.child and not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
