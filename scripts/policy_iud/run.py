import argparse
import fcntl
import math
import os
import resource
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from decode_live_asr_study import Guard, LIMITS, Tree
from guard_spoken_reasoning import THREAD_LIMITS, environment
from policy_iud import ROOT, SOURCE, read, save, sha
from policy_iud.audio import AUDIO
from policy_iud.options import KEY
from policy_iud.protocol import DESIGN, LOCK, OUT, REPLAY, SCORES, SEAL, STAGES, committed, verify

LIMIT = read(DESIGN)["compute"]
PARENT = "POLICY_IUD_PARENT"
MODULE = "policy_iud.run"
LOGS = OUT / "guard"
MIB = 2**20


def reason(sample, growth, peak, remaining, active):
    if sample.pressure != LIMIT["pressure"]:
        return "pressure"
    if sample.available < LIMIT["active_gib" if active else "initial_gib"] or sample.free < LIMIT["min_swap_mib"]:
        return "headroom"
    if growth > (LIMIT["max_growth_mib"] if active else 0):
        return "swap_growth"
    if peak >= (LIMIT["max_mib"] - 32) * MIB:
        return "memory_cap"
    if remaining <= 3:
        return "deadline"


class Supervisor(Guard):
    active = False

    def observe(self, peak=0):
        sample = self.slot.sample()
        self.slot.minimum_gb = min(self.slot.minimum_gb, sample.available)
        self.slot.minimum_swap_mib = min(self.slot.minimum_swap_mib, sample.free)
        self.low = min(self.low, sample.used)
        self.growth = max(self.growth, sample.used - self.low)
        self.max_level = max(self.max_level, sample.pressure)
        return reason(sample, self.growth, peak, self.remaining, self.active)

    def start(self):
        if LIMITS["available_gib"] != LIMIT["initial_gib"] or LIMITS["stable_s"] != LIMIT["stable_s"]:
            raise ValueError("Unexpected system preflight defaults")
        super().start()
        self.active = True
        self.require()


def protected(path):
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    current = Path(os.path.abspath(os.fsdecode(path)))
    return current == KEY or current.is_relative_to(SOURCE) and not current.is_relative_to(AUDIO)


def blind(event, args):
    if event == "open" and protected(args[0]):
        raise PermissionError("Held labels and original actor metadata require committed predictions")


def slot(start, end):
    now = datetime.now(UTC)
    if not datetime.fromisoformat(start) <= now < datetime.fromisoformat(end):
        raise SystemExit("Outside approved CPU window")
    if (start, end) != (LIMIT["start"], LIMIT["end"]) and not REPLAY:
        raise SystemExit("Use a separately approved window for replay")
    if REPLAY:
        committed(SCORES)
        committed(SEAL)
    os.environ.update(DECODE_LIVE_ASR_FROM=start, DECODE_LIVE_ASR_UNTIL=end)


def worker(stage):
    if os.environ.get(PARENT) != str(os.getppid()) or os.getpgrp() != os.getpid():
        raise SystemExit("Expected the supervised CPU child")
    slot(os.environ["DECODE_LIVE_ASR_FROM"], os.environ["DECODE_LIVE_ASR_UNTIL"])
    if any(os.environ.get(name) != "1" for name in THREAD_LIMITS) or (
        os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider"
        or os.environ.get("HF_HUB_OFFLINE") != "1"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise SystemExit("Unexpected device or thread settings")
    os.setpriority(os.PRIO_PROCESS, 0, LIMIT["nice"])
    if os.getpriority(os.PRIO_PROCESS, 0) < LIMIT["nice"]:
        raise SystemExit("Scheduling mismatch")
    if stage != "score":
        sys.addaudithook(blind)
    else:
        committed(SEAL)
    verify()
    if stage in {"v5", "guided", "gamma"}:
        from policy_iud.capture import acoustic

        acoustic(stage)
    elif stage == "asr":
        from policy_iud.capture import speech

        speech()
    elif stage == "features":
        from policy_iud.features import extract

        extract()
    elif stage == "predict":
        from policy_iud.predict import predict_all

        predict_all()
    elif stage == "score":
        from policy_iud.score import score

        score()
    else:
        raise ValueError("Unknown stage")
    print("worker_peak_mib", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / MIB, 3), flush=True)


def finite(x):
    return round(x, 4) if math.isfinite(x) else None


def record(guard, stage, start, peak, status, stop):
    end = datetime.now(UTC)
    log = {
        "stage": stage, "start": start.isoformat(), "end": end.isoformat(),
        "seconds": (end - start).total_seconds(), "status": status, "stop": stop, "lock": sha(LOCK),
        "peak_mib": round(peak / MIB, 3),
        "available_gib": finite(guard.slot.minimum_gb), "free_swap_mib": finite(guard.slot.minimum_swap_mib),
        "pressure": guard.max_level, "growth_mib": finite(guard.growth),
    }
    path = LOGS / (start.strftime("%Y%m%d-%H%M%S-%f") + "-" + stage + ".json")
    save(path, log)
    print("guard", log, flush=True)


def run_stage(guard, stage):
    env = environment() | {
        PARENT: str(os.getpid()), "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "src:scripts:.",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
    }
    tree = Tree()
    start = datetime.now(UTC)
    stop = None
    peak = 0
    guard.require()
    child = subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", MODULE, "worker", "--stage", stage],
        env=env, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
    )
    try:
        while True:
            try:
                child.wait(timeout=.04)
            except subprocess.TimeoutExpired:
                try:
                    tree.update(child.pid)
                except OSError:
                    if child.poll() is None:
                        raise
            parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = max(peak, tree.bound + parent)
            stop = guard.observe(peak)
            if stop or child.returncode is not None:
                break
    finally:
        if child.poll() is None or child.returncode:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=3)
        high = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        if high + resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= LIMIT["max_mib"] * MIB:
            stop = stop or "reaped_memory_cap"
        record(guard, stage, start, peak, child.returncode, stop)
    if stop or child.returncode:
        raise SystemExit("Stopped with immutable completed observations")
    save(OUT / (stage + ".complete.json"), {"stage": stage, "lock": sha(LOCK)})


def supervised(stage, start, end):
    slot(start, end)
    verify()
    if stage == "score":
        committed(SEAL)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT.parent / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / (stage + ".complete.json")).exists():
            raise SystemExit("Complete stage already exists. Use offline verification or a fresh replay")
        guard = Supervisor()
        before = datetime.now(UTC)
        try:
            guard.start()
        except BaseException as error:
            record(guard, "preflight", before, 0, 1, str(error))
            raise
        record(guard, "preflight", before, 0, 0, None)
        for name in ((stage,) if stage == "score" else STAGES[:-1]):
            marker = OUT / (name + ".complete.json")
            if marker.exists() and name != "score":
                if read(marker) != {"stage": name, "lock": sha(LOCK)}:
                    raise ValueError("Stale completion marker")
                continue
            run_stage(guard, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("predict", "score", "worker"))
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--start", default=LIMIT["start"])
    parser.add_argument("--end", default=LIMIT["end"])
    args = parser.parse_args()
    if args.operation == "worker":
        worker(args.stage)
    else:
        supervised(args.operation, args.start, args.end)


if __name__ == "__main__":
    main()
