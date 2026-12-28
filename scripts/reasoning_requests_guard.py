import argparse
import ctypes
import json
import os
import resource
import signal
import subprocess
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from guard_spoken_reasoning import THREAD_LIMITS
from scripts import reasoning_requests_job as job
from scripts.reasoning_direct_fifo_guard import members
from scripts.reasoning_requests import require, sha
from scripts.reasoning_styletalk_stage import Guard


def worker(stage, pin):
    require(os.environ.get("REQUESTS_PARENT") == str(os.getppid()), "supervisor")
    if stage == "register":
        sys.path.insert(0, str(ROOT / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_requests")
        outcome = unittest.TextTestRunner(verbosity=1).run(suite)
        require(outcome.testsRun > 0 and outcome.wasSuccessful() and not outcome.skipped, "tests")
        require("torch" not in sys.modules and "transformers" not in sys.modules, "unexpected_import")
        return {"passed": outcome.testsRun, "design": job.registration()}
    plan = job.verified(pin)
    require(job.validation("register", pin)["lock"] == pin, "registration")
    if stage == "tokenizer":
        require(job.validation("mock", pin)["seal"], "mock")
        from scripts.reasoning_requests_mock import tokenizer_check
        return tokenizer_check(plan)
    from scripts.reasoning_requests_mock import validate
    return validate()


def group_peak(guard, library, proc):
    family = members(library, proc.pid)
    require(proc.pid in family or proc.poll() is not None, "worker_group")
    total = 0
    for pid in family:
        try:
            total += guard.peak(pid)
        except PermissionError:
            task = (ctypes.c_uint64 * 12)()
            count = library.proc_pidinfo(pid, 4, 0, task, ctypes.sizeof(task))
            if count == ctypes.sizeof(task) and task[1] > 0:
                total += task[1]
                guard.log["rss_fallbacks"] = guard.log.get("rss_fallbacks", 0) + 1
            elif pid in members(library, proc.pid) and proc.poll() is None:
                result = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "rss="],
                                        capture_output=True, timeout=.5, stdin=subprocess.DEVNULL)
                if result.returncode == 0 and result.stdout.strip().isdigit() and int(result.stdout) > 0:
                    total += int(result.stdout) * 1024 + 12 * 2**20
                    guard.log["ps_samples"] = guard.log.get("ps_samples", 0) + 1
                elif pid in members(library, proc.pid) and proc.poll() is None:
                    raise
        except OSError:
            if pid in members(library, proc.pid) and proc.poll() is None:
                raise
    return total


def supervise(guard, command, env, timeout):
    guard.check(launch=True)
    library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    stop = min(guard.stop - 2, time.monotonic() + timeout)
    with subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          start_new_session=True) as proc:
        try:
            while True:
                require(time.monotonic() < stop, "timeout")
                guard.check(child=group_peak(guard, library, proc))
                try:
                    data, _ = proc.communicate(timeout=.025)
                    break
                except subprocess.TimeoutExpired:
                    pass
            guard.check(child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            require(not members(library, proc.pid), "worker_descendants")
            require(proc.returncode == 0, "subprocess")
            return json.loads(data)
        finally:
            if proc.poll() is None or members(library, proc.pid):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=2)


def execute(args):
    start, end = (datetime.fromisoformat(bound) for bound in (args.start, args.end))
    require(all(t.utcoffset() is not None and not t.utcoffset().total_seconds() for t in (start, end)), "utc")
    require(start.timestamp() <= time.time() < end.timestamp() - 15, "window")
    cap = args.mib
    require(0 < cap <= {"register": 140, "mock": 600, "tokenizer": 950}[args.stage], "cap")
    require(args.launch >= (9 if args.stage == "tokenizer" else 8) and args.live >= 7, "memory_floor")
    limits = dict(window_utc=(args.start, args.end), pressure=1, combined_mib=cap,
                  minimum_gib={"launch": args.launch, "live": args.live})
    guard = Guard({"schema": limits}, args.lock, None)
    guard.log.update(stage=args.stage, limits=limits)
    env = os.environ | dict.fromkeys(THREAD_LIMITS, "1")
    env.update(REQUESTS_PARENT=str(os.getpid()), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    try:
        status = supervise(guard, ["colab-pool", "status", "--json"], env, 18)
        require("host" in status and "accounts" in status, "status")
        guard.log["status_utc"] = job.now()
        guard.log["accounts_checked"] = len(status["accounts"])
        until = time.monotonic() + 5
        while time.monotonic() < until:
            guard.check(launch=True)
            time.sleep(.05)
        require(guard.stop - time.monotonic() > 10, "remaining")
        flags = ["-B", "-S"] if args.stage == "register" else ["-B"]
        command = [sys.executable, *flags, __file__, args.stage, "--child"]
        if args.stage != "register":
            require(args.lock, "missing_pin")
            command.extend(["--lock", args.lock])
        begin = time.monotonic()
        result = supervise(guard, command, env, 65 if args.stage == "tokenizer" else 25)
        guard.log["worker_seconds"] = time.monotonic() - begin
        if args.stage == "register":
            require(result["design"] == job.registration(), "source_change")
            require(not job.LOCK.exists(), "locked")
            guard.check()
            job.save(job.LOCK, {"created_utc": job.now(), **result})
            result = job.preview(sha(job.LOCK.read_bytes())) | {"passed": result["passed"]}
            guard.log["pin"] = result["lock"]
        guard.check()
        guard.log.update(ok=True, result=result)
        guard.log["end_utc"] = job.now()
        evidence = guard.log.copy()
        if args.stage == "register":
            evidence["result"] = {k: v for k, v in result.items() if k != "command_preview"}
        job.save(job.REGISTRY / (args.stage + ".json"), evidence)
    finally:
        guard.log["end_utc"] = job.now()
        print(json.dumps(guard.log, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("register", "mock", "tokenizer"))
    parser.add_argument("--lock")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--mib", type=int, default=140)
    parser.add_argument("--launch", type=float, default=8)
    parser.add_argument("--live", type=float, default=7)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(worker(args.stage, args.lock)))
    else:
        execute(args)


if __name__ == "__main__":
    main()
