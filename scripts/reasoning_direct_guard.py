from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
import subprocess
import sys
import time
import unittest
from datetime import UTC, datetime

from guard_spoken_reasoning import environment, preflight, pressure, usage
from reasoning_direct_store import OUT, ROOT, Study, execution, file_hash, protocol, require, timestamp
from synthesis_focus_guard import swap
from synthesis_focus_slot import MacMemory

LIMITS = {
    "questions": 120, "groups": 120, "audio": 120, "tests": 120, "asr": 650, "tokens": 150,
    "parity": 260, "prefix": 120, "predictions": 120, "review": 120, "grades": 120, "score": 120,
}
CPU = {"tests", "asr", "tokens", "parity"}


def execute(stage, phase, isolated=False, renderer_runtime=False):
    protocol()
    execution()
    if stage in CPU:
        folder = ROOT / f".venv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
        sys.path.extend([str(ROOT / "src"), str(folder)])
    study = Study()
    if isolated:
        require(stage == "parity" and phase == "dev", "Only isolated development parity is authorized")
        from reasoning_direct_parity import isolated_parity
        isolated_parity(study)
        return
    if stage == "tests":
        suite = unittest.defaultTestLoader.discover("tests", "test_reasoning_direct*.py")
        status = unittest.TextTestRunner().run(suite)
        require(status.wasSuccessful() and not status.skipped and status.testsRun, "Synthetic test failure")
    elif stage == "questions":
        from reasoning_direct_data import questions
        questions(study)
    elif stage == "groups":
        from reasoning_direct_groups import run
        run(study)
    elif stage == "audio":
        from reasoning_direct_data import audio
        audio(study)
    elif stage == "asr":
        from reasoning_direct_asr import run
        run(study, phase)
    elif stage == "prefix":
        from reasoning_direct_asr import prefix_lock
        prefix_lock(study)
    elif stage in ("tokens", "parity"):
        from reasoning_direct_inputs import parity, tokens
        {"tokens": tokens, "parity": parity}[stage](study, phase)
    elif stage == "predictions":
        from reasoning_direct_records import predictions
        predictions(study, phase)
    else:
        from reasoning_direct_grade import grades, review, score
        {"review": review, "grades": grades, "score": score}[stage](study, phase)
    disallowed = {"torch", "mlx"} if stage == "asr" else {"torch", "mlx", "onnxruntime", "ctranslate2"}
    if renderer_runtime:
        disallowed.remove("torch")
    require(not disallowed & sys.modules.keys(), "Unexpected model imports")


class Monitor:
    def __init__(self, stage, deadline):
        self.memory = MacMemory()
        self.available = self.memory.available()
        self.baseline = self.memory.stats.remaining[3]
        self.low, free = swap()
        self.deadline = deadline
        self.stage = stage
        self.metrics = {
            "stage": stage, "started": timestamp(), "cap_mib": LIMITS[stage], "max_mib": 0,
            "min_gib": self.available, "min_swap_mib": free, "growth_mib": 0, "swapouts": 0,
            "pressure": 0, "ok": False,
        }

    def check(self, rss=0, starting=False):
        used, free = swap()
        self.low = min(self.low, used)
        values = self.metrics
        values["min_gib"] = min(values["min_gib"], self.memory.available())
        values["min_swap_mib"] = min(values["min_swap_mib"], free)
        values["growth_mib"] = max(values["growth_mib"], used - self.low)
        values["swapouts"] = max(values["swapouts"], self.memory.stats.remaining[3] - self.baseline)
        values["pressure"] = max(values["pressure"], pressure())
        values["max_mib"] = max(values["max_mib"], rss / 2**20)
        if (
            values["pressure"] != 1 or values["growth_mib"] > (0 if starting else 8) or values["swapouts"]
            or values["max_mib"] >= values["cap_mib"] or time.monotonic() >= self.deadline - 0.6
            or self.stage in CPU and (values["min_gib"] < 8.5 or values["min_swap_mib"] < 800)
        ):
            raise SystemExit("Direct study resource or time stop")

    def observe(self, process):
        while process.poll() is None:
            try:
                data = usage(process.pid)
            except OSError:
                if process.poll() is None:
                    raise
                break
            self.check(max(data.resident_bytes, data.physical_bytes, data.peak_physical_bytes))
            try:
                process.wait(timeout=0.04)
            except subprocess.TimeoutExpired:
                pass
        self.check(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        require(process.returncode == 0, "Guarded stage failed")
        self.metrics["ok"] = True


def supervise(args):
    deadline = time.monotonic() + args.until.timestamp() - time.time()
    if args.renderer_runtime:
        deadline = min(deadline, time.monotonic() + 29)
    require(deadline > time.monotonic() + 8, "Approved window too short")
    if args.stage in {"asr", "parity"}:
        require(deadline > time.monotonic() + 23, "Insufficient time for resource check")
        preflight()
    monitor = Monitor(args.stage, deadline)
    start = time.monotonic()
    monitor.metrics["phase"] = args.phase
    try:
        for i in range(25 if args.stage in CPU else 1):
            if i:
                time.sleep(0.25)
            monitor.check(starting=True)
        env = environment() | {
            "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
            "DIRECT_PARENT_PID": str(os.getpid()), "HF_HUB_OFFLINE": "1",
        }
        env.pop("DIRECT_PARITY_FIRST", None)
        command = [sys.executable, "-B", "-S", "-u", __file__, *sys.argv[1:], "--child"]
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, env=env)
        try:
            monitor.observe(child)
            if args.stage in ("asr", "parity"):
                name = args.phase + ("_asr" if args.stage == "asr" else "_plan")
                monitor.metrics["receipt_sha256"] = file_hash(Study().public(name))
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=2)
    finally:
        monitor.metrics.update(ended=timestamp(), wall_s=time.monotonic() - start)
        with (OUT / "guard.jsonl").open("a") as stream:
            print(json.dumps(monitor.metrics), file=stream)
        print(json.dumps(monitor.metrics), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=tuple(LIMITS))
    parser.add_argument("--phase", choices=("dev", "blind"), default="dev")
    parser.add_argument("--until", required=True, type=datetime.fromisoformat)
    parser.add_argument("--isolated", action="store_true")
    parser.add_argument("--renderer-runtime", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(sys.platform == "darwin" and sys.flags.no_site and ROOT == ROOT.cwd(), "Use local Python -S")
    require(args.until.tzinfo == UTC and args.until > datetime.now(UTC), "Need an approved UTC deadline")
    require(args.phase == "dev" or args.stage not in ("tests", "audio", "groups", "questions", "prefix"),
            "Unexpected phase")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if args.renderer_runtime:
        from reasoning_direct_store import committed, read
        require(args.stage == "parity" and args.phase == "dev" and not args.isolated, "Development parity only")
        study = Study()
        addendum = study.public("dev_renderer_runtime")
        committed(addendum)
        rule = read(addendum)
        require(rule["candidate_sha256"] == file_hash(study.local("dev_candidate"))
                and rule["guard_sha256"] == file_hash(ROOT / "scripts/reasoning_direct_guard.py")
                and rule["cap_mib"] == 512, "Renderer retry inputs changed")
        LIMITS["parity"] = rule["cap_mib"]
    if args.child:
        require(os.getenv("DIRECT_PARENT_PID") == str(os.getppid()), "Missing resource supervisor")
        execute(args.stage, args.phase, args.isolated, args.renderer_runtime)
    else:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "study.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            supervise(args)


if __name__ == "__main__":
    main()
