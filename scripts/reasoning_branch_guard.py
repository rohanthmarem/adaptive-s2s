import fcntl
import json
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

from action_transfer_value_guard import workers
from guard_spoken_reasoning import environment, pressure, usage
from synthesis_focus_guard import swap

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "out/reasoning_branch"
CAP = 125


def pages():
    stats = subprocess.check_output(["vm_stat"], stdin=subprocess.DEVNULL, text=True, timeout=3)
    size = int(re.search(r"page size of (\d+) bytes", stats)[1])
    rows = {name: int(n) for name, n in re.findall(r"^(.+?):\s+(\d+)\.", stats, re.MULTILINE)}
    available = sum(rows[k] for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
    return {
        "available_gib": available * size / 2**30,
        "file_backed_gib": rows["File-backed pages"] * size / 2**30,
        "swapouts": rows["Swapouts"],
    }


def permitted_workers(alongside):
    active = list(workers())
    if not active or not alongside:
        return active
    table = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,rss=,args="], stdin=subprocess.DEVNULL, text=True, timeout=3
    )
    processes = {}
    for line in table.splitlines():
        fields = line.split(None, 3)
        if len(fields) == 4:
            pid, parent, rss, command = fields
            processes[int(pid)] = (int(parent), int(rss), command)
    child = ".venv/bin/python -u scripts/v6_paper_repeat.py --resume-folds grow18_pretrained"
    wrapper = ".venv/bin/python out/encoder_v6/low_cpu.py " + child
    folds = [
        (pid, parent) for pid, (parent, rss, cmd) in processes.items() if cmd == child and rss <= 608 * 1024
    ]
    if len(folds) == 1:
        pid, parent = folds[0]
        if parent in processes and processes[parent][2] == wrapper:
            return sorted(set(active) - {pid, parent})
    return active


def preflight(minimum, free_limit, alongside):
    used, free = swap()
    level = pressure()
    stats = pages() | {"swap_free_mib": free, "pressure": level, "workers": permitted_workers(alongside)}
    if (
        level not in (1, 2)
        or free < free_limit
        or stats["file_backed_gib"] < 2.7
        or stats["available_gib"] < minimum
        or stats["workers"]
    ):
        raise SystemExit(f"Deferred {stats}")
    return used, stats


def dispatch(mode):
    if mode == "test":
        tests = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_reasoning_branch*.py")
        if not unittest.TextTestRunner().run(tests).wasSuccessful():
            raise SystemExit(1)
    elif mode == "tokenizer":
        from reasoning_branch_tokens import Vocabulary

        print(Vocabulary().verify())
    else:
        import benchmark_reasoning_branch as study

        study.run(mode, CACHE)


def main(mode, option=None):
    if mode not in ("test", "tokenizer", "measure", "verify", "copy"):
        raise SystemExit("Expected test, tokenizer, measure, verify or copy")
    if option is not None and (mode == "copy" or option != "--alongside-fold"):
        raise SystemExit("Unexpected worker mode")
    free_limit = 900 if mode == "copy" else 480
    if sys.platform != "darwin" or Path.cwd() != ROOT:
        raise SystemExit("Use the project root on Darwin")
    os.setpriority(os.PRIO_PROCESS, 0, 16)
    os.environ.update(environment() | {"CUDA_VISIBLE_DEVICES": ""})
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial, before = preflight(6, free_limit, option)
        time.sleep(5)
        current, after = preflight(6, free_limit, option)
        if before["swapouts"] != after["swapouts"] or current > initial:
            raise SystemExit(f"Unstable swap {before} {after}")
        start = time.monotonic()
        stats = {
            "mode": mode,
            "alongside_fold_allowed": bool(option),
            "cap_mib": CAP,
            "preflight": after,
            "peak_mib": 0,
            "growth_mib": 0,
            "pressure": 0,
            "ok": False,
        }

        def check(*_):
            state = usage(os.getpid())
            peak = max(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                state.resident_bytes,
                state.peak_physical_bytes,
                state.physical_bytes,
            )
            used, free = swap()
            level = pressure()
            stats["pressure"] = max(stats["pressure"], level)
            stats["peak_mib"] = max(stats["peak_mib"], peak / 2**20)
            stats["growth_mib"] = max(stats["growth_mib"], used - initial)
            if (
                level not in (1, 2)
                or free < free_limit
                or stats["growth_mib"] > 0
                or stats["peak_mib"] >= CAP
                or time.monotonic() - start >= 55
            ):
                raise SystemExit("Stopped at the local resource limit")

        signal.signal(signal.SIGALRM, check)
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.02, 0.02)
            dispatch(mode)
            check()
            stats["ok"] = True
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            stats["seconds"] = round(time.monotonic() - start, 4)
            stats["end_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
            with (CACHE / "guard.jsonl").open("a") as out:
                print(json.dumps(stats), file=out)
            print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
