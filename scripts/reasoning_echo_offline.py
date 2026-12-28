import argparse
import io
import json
import os
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts import reasoning_echo as echo
from scripts import reasoning_echo_census as census
from scripts import reasoning_echo_guard as acquired
from scripts.reasoning_requests_guard import Guard, THREAD_LIMITS, supervise

PLAN = echo.PLAN.with_name("census.json")
RECEIPT = echo.PLAN.with_name("acquisition.json")
FOLDER = echo.WORK / "census_v1"
WINDOW = ["2026-12-28T12:35:40Z", "2026-12-28T12:37:30Z"]
LIMITS = {
    "window_utc": WINDOW, "minimum_gib": {"launch": 9, "live": 9}, "pressure": 1,
    "combined_mib": 250, "swap_growth_mib": 0, "swapouts": 0, "stable_seconds": 5,
    "wall_seconds": 60, "threads": 1,
}


def validate_plan(pin):
    raw = PLAN.read_bytes()
    echo.check(echo.git_blob(raw) == pin, "protocol")
    plan = echo.parse(raw)
    echo.check(plan["schema"] == LIMITS and plan["revision"] == echo.REV and plan["repo"] == echo.REPO, "plan")
    echo.check(plan["expected"] == echo.COUNTS and plan["published"] == census.PUBLISHED, "denominators")
    echo.check(plan["stage"] == "offline_metadata_only" and plan["output"] == "aggregate_only", "stage")
    for name, digest in plan["source_git_blobs"].items():
        path = ROOT / name
        echo.check(path.resolve(strict=True) == path and echo.git_blob(path.read_bytes()) == digest, "source_changed")
    receipt = echo.parse(RECEIPT.read_bytes())["guard"]
    echo.check(receipt["ok"] and receipt["pin"] == plan["acquisition_pin"], "receipt")
    recovery = acquired.validate_plan(receipt["pin"])
    return plan, receipt, recovery["preserve"]["guard"]


def check_time(stamp):
    begin, end = (datetime.fromisoformat(t).timestamp() for t in WINDOW)
    echo.check(begin <= stamp and stamp + LIMITS["wall_seconds"] + 3 <= end, "window")


def inputs(prior, listing):
    return {
        "first": prior / "guard.json",
        "second": listing / "guard.json",
        **{s: prior / f"{s}.json" for s in echo.COUNTS},
        **{s + "_tree": listing / f"{s}_paths.json" for s in echo.COUNTS},
    }


def restrict(allowed):
    names = {str(p) for p in allowed}

    def audit(event, args):
        if event == "open":
            path, _, flags = args
            echo.check(str(path) in names and not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC),
                       "read_only")
        if event.startswith(("socket.", "subprocess.", "ctypes.", "os.exec", "os.posix_spawn")) or event in {
            "os.system", "os.fork", "os.chdir", "os.listdir", "os.scandir", "os.remove", "os.rename", "os.mkdir"
        }:
            raise echo.Stop("offline_only")

    return audit


def read_cache(paths, current, original):
    blobs = {}
    for key, path in paths.items():
        echo.check(path.resolve(strict=True) == path and path.stat().st_size <= echo.MAX_BYTES, "cache_path")
        blobs[key] = path.read_bytes()
    echo.check(echo.parse(blobs["first"]) == original and echo.parse(blobs["second"]) == current, "chain")
    for source, n in echo.COUNTS.items():
        expected = current["sources"][source]
        echo.check(expected["count"] == n, "population")
        echo.verify_source(blobs[source], expected)
        echo.check(echo.sha(blobs[source]) == expected["sha256"], "index_digest")
        echo.check(echo.sha(blobs[source + "_tree"]) == expected["inventory"]["sha256"], "inventory_digest")
    docs, trees = {}, {}
    for source, n in echo.COUNTS.items():
        expected = current["sources"][source]
        doc = echo.parse(blobs.pop(source))
        echo.check(isinstance(doc, list) and len(doc) == n, "population")
        schema = echo.read_schema(doc)
        echo.check(all(expected[k] == v for k, v in schema.items()), "schema")
        tree = echo.parse(blobs.pop(source + "_tree"))
        echo.check(isinstance(tree, dict) and len(tree) == expected["inventory"]["files"], "tree_length")
        echo.check(all(k.startswith(f"data_{source}/audio/") for k in tree), "tree_origin")
        docs[source], trees[source] = doc, tree
    return docs, trees


def tests():
    sys.path.insert(0, str(ROOT / "tests"))
    suite = unittest.defaultTestLoader.loadTestsFromNames(["test_reasoning_echo", "test_reasoning_echo_census"])
    result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    failed = [test.id().split(".")[-1] for test, _ in result.errors + result.failures]
    return {"ran": result.testsRun, "failed": len(result.failures), "errors": len(result.errors),
            "skipped": len(result.skipped), "failed_tests": failed}


def worker(pin):
    echo.check(os.environ.get("ECHO_OFFLINE_PARENT") == str(os.getppid()), "supervisor")
    echo.check(sys.flags.no_site and all(os.environ.get(k) == "1" for k in THREAD_LIMITS), "threads")
    echo.check(FOLDER.resolve(strict=True) == FOLDER and (FOLDER / "begin.json").is_file(), "output")
    plan, current, original = validate_plan(pin)
    result = tests()
    echo.save(FOLDER / "tests.json", result)
    if result["failed_tests"] or result["skipped"] or result["ran"] != plan["tests"]:
        return {"ok": False, "reason": "tests", "tests": result}
    paths = inputs(acquired.PRIOR, acquired.FOLDER)
    sys.addaudithook(restrict(paths.values()))
    stage = "verify_cache"
    try:
        docs, trees = read_cache(paths, current, original)
        stage = "aggregate"
        t0 = time.monotonic()
        report = census.report(docs, trees)
        return {"ok": True, "tests": result, "aggregation_seconds": round(time.monotonic() - t0, 4), "report": report}
    except Exception as exc:
        return {"ok": False, "reason": acquired.reason(exc), "tests": result, "at": stage}


def run(pin, freeze):
    start = time.monotonic()
    check_time(time.time())
    echo.check(sys.platform == "darwin" and sys.flags.no_site and Path.cwd() == ROOT, "environment")
    echo.check(echo.OID.fullmatch(freeze) and FOLDER.resolve() == FOLDER, "output")
    plan, _, _ = validate_plan(pin)
    FOLDER.mkdir(mode=0o700, parents=True)
    echo.save(FOLDER / "begin.json", {"pin": pin, "freeze": freeze, "utc": echo.now()})
    log = {"ok": False, "pin": pin, "freeze": freeze}
    try:
        guard = Guard(plan, pin, freeze)
        guard.stop = min(guard.stop, start + LIMITS["wall_seconds"] - 2)
        log = guard.log
        env = dict.fromkeys(THREAD_LIMITS, "1")
        env.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        status = supervise(guard, ["colab-pool", "status", "--json"], os.environ | env, 14)
        echo.check("host" in status and "accounts" in status, "status")
        log.update(status_utc=echo.now(), accounts_checked=len(status["accounts"]))
        del status
        stable = time.monotonic() + LIMITS["stable_seconds"]
        while time.monotonic() < stable:
            guard.check(launch=True)
            time.sleep(.05)
        guard.check(launch=True)
        env.update(ECHO_OFFLINE_PARENT=str(os.getpid()), LC_ALL="C", PYTHONUTF8="1", TMPDIR=str(FOLDER))
        command = [sys.executable, "-B", "-S", __file__, "--pin", pin, "--child"]
        result = supervise(guard, command, env, 44)
        guard.check()
        if result["ok"]:
            validate_plan(pin)
            guard.check()
        log.update(result)
    except Exception as exc:
        log.update(ok=False, reason=acquired.reason(exc))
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
        result = {"ok": False, "reason": acquired.reason(exc)}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return int(not args.child and not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
