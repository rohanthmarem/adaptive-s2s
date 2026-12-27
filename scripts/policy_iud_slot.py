import argparse
import fcntl
import math
import re
import resource
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

from policy_iud import EXP, ROOT, read, save, sha
from policy_iud import run
from policy_iud.audit import POST, token_files
from policy_iud.protocol import GUARD, LOCK, OUT, SCORES, SEAL, STAGES, committed, verify

SPEC = EXP / "capacity.json"
AUX = OUT / "capacity"
LEVELS = run.LIMIT | {
    "min_swap_mib": 660, "initial_gib": 10.6, "initial_file_gib": 5.3, "active_file_gib": 4.,
    "no_swapouts": True, "active_credit": "measured_combined_peak_bounded_by_max_mib",
}


def registration():
    return {
        "original": sha(LOCK), "guard": sha(Path(__file__)),
        "tests": sha(ROOT / "tests/test_policy_iud_slot/test_slot.py"),
        "unchanged_worker": sha(Path(run.__file__)),
        "compute": LEVELS, "previous": run.LIMIT,
    }


def reference():
    raw = subprocess.run(
        ["vm_stat"], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL, timeout=3,
    ).stdout
    backed = int(re.search(r"File-backed pages:\s+(\d+)", raw)[1])
    return backed * resource.getpagesize() / 2**30, int(re.search(r"Swapouts:\s+(\d+)", raw)[1])


def metrics(vm):
    return (vm.remaining[5] & 0xFFFFFFFF) * resource.getpagesize() / 2**30, vm.remaining[3]


def headroom(available, peak, active):
    credit = min(peak / 2**30, LEVELS["max_mib"] / 1024) if active else 0.
    return available + credit


def stop(sample, backed, outs, growth, peak, remaining, active):
    if sample.pressure != LEVELS["pressure"]:
        return "pressure"
    if outs:
        return "swapouts"
    if (
        sample.free < LEVELS["min_swap_mib"] or sample.available < LEVELS["active_gib"]
        or headroom(sample.available, peak, active) < LEVELS["initial_gib"]
    ):
        return "headroom"
    if backed < LEVELS["active_file_gib" if active else "initial_file_gib"]:
        return "file_backed"
    if growth > (LEVELS["max_growth_mib"] if active else 0):
        return "swap_growth"
    if peak >= (LEVELS["max_mib"] - 32) * run.MIB:
        return "memory_cap"
    if remaining <= 3:
        return "deadline"


class Capacity(run.Supervisor):
    def __init__(self):
        super().__init__()
        self.backed, self.initial = reference()
        self.outs = self.initial
        self.samples = 0
        self.stable = self.peak = 0
        self.minimum = math.inf

    def observe(self, peak=0):
        sample = self.slot.sample()
        self.peak = max(self.peak, peak)
        backed, self.outs = metrics(self.slot.memory.stats)
        if not self.samples:
            if abs(backed - self.backed) > .25:
                return "kernel_counter_mismatch"
            self.first = monotonic()
        self.samples += 1
        self.backed = min(self.backed, backed)
        self.minimum = min(self.minimum, headroom(sample.available, self.peak, self.active))
        self.slot.minimum_gb = min(self.slot.minimum_gb, sample.available)
        self.slot.minimum_swap_mib = min(self.slot.minimum_swap_mib, sample.free)
        self.low = min(self.low, sample.used)
        self.max_level = max(self.max_level, sample.pressure)
        self.growth = max(self.growth, sample.used - self.low)
        return stop(sample, self.backed, self.outs - self.initial, self.growth, self.peak, self.remaining, self.active)

    def start(self):
        super().start()
        self.stable = monotonic() - self.first
        if self.stable < LEVELS["stable_s"]:
            raise SystemExit("Unstable capacity")

    def extra(self):
        return {
            "guard": sha(SPEC), "samples": self.samples, "stable_s": self.stable,
            "file_gib": self.backed, "initial_swapouts": self.initial, "swapouts": self.outs,
            "minimum_adjusted_gib": run.finite(self.minimum), "cumulative_peak_mib": self.peak / run.MIB,
        }


def execute(stage):
    run.slot(LEVELS["start"], LEVELS["end"])
    if stage == "score":
        committed(SEAL)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT.parent / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / (stage + ".complete.json")).exists():
            raise SystemExit("Already complete")
        guard = Capacity()

        def track(name, job):
            before = set(run.LOGS.glob("*.json"))
            started = datetime.now(UTC)
            try:
                job()
            except BaseException as error:
                if set(run.LOGS.glob("*.json")) == before:
                    run.record(guard, name, started, guard.peak, 1, str(error))
                raise
            finally:
                for path in set(run.LOGS.glob("*.json")) - before:
                    if read(path)["stage"] != name:
                        raise ValueError("Concurrent job")
                    save(AUX / path.name, guard.extra() | {"event": sha(path)})

        def preflight():
            before = datetime.now(UTC)
            try:
                guard.start()
            except BaseException as error:
                run.record(guard, "preflight", before, 0, 1, str(error))
                raise
            run.record(guard, "preflight", before, 0, 0, None)

        track("preflight", preflight)
        print("capacity", guard.extra(), flush=True)
        for name in ((stage,) if stage == "score" else STAGES[:-1]):
            marker = OUT / (name + ".complete.json")
            if marker.exists():
                if read(marker) != {"stage": name, "lock": sha(LOCK)}:
                    raise ValueError("Stale output")
                continue
            track(name, lambda: run.run_stage(guard, name))


def audit():
    valid, records = [], []
    begin, end = (datetime.fromisoformat(LEVELS[k]) for k in ("start", "end"))
    last = begin
    for path in sorted(run.LOGS.glob("*.json")):
        row = read(path)
        extra = read(AUX / path.name)
        start, until = (datetime.fromisoformat(row[k]) for k in ("start", "end"))
        if not last <= start < until <= end or extra["event"] != sha(path):
            raise ValueError("Overlapping, modified or out-of-slot observations")
        if extra["guard"] != sha(SPEC) or row["lock"] != sha(LOCK):
            raise ValueError("Modified guard or prediction manifest")
        last = until
        records.append(row | extra)
        if row["status"] or row["stop"]:
            continue
        launch = row["stage"] == "preflight"
        if (
            row["pressure"] != LEVELS["pressure"] or row["free_swap_mib"] < LEVELS["min_swap_mib"]
            or row["available_gib"] < LEVELS["initial_gib" if launch else "active_gib"]
            or row["growth_mib"] > (0 if launch else LEVELS["max_growth_mib"])
            or extra["file_gib"] < LEVELS["initial_file_gib" if launch else "active_file_gib"]
            or extra["minimum_adjusted_gib"] < LEVELS["initial_gib"]
            or extra["initial_swapouts"] != extra["swapouts"] or extra["stable_s"] < LEVELS["stable_s"]
            or extra["cumulative_peak_mib"] >= LEVELS["max_mib"] or row["peak_mib"] >= LEVELS["max_mib"]
        ):
            raise ValueError("Capacity check failed")
        if not launch:
            valid.append(row["stage"])
    if valid != list(STAGES):
        raise ValueError("Unverified stage")
    return {"capacity": sha(SPEC), "seal": sha(SEAL), "score": sha(SCORES), "attempts": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "preflight", "predict", "score", "audit", "verify"))
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    verify()
    if args.operation == "freeze":
        if OUT.exists():
            raise ValueError("Experiment already started")
        save(SPEC, registration())
    else:
        committed(SPEC)
        if registration() != read(SPEC):
            raise ValueError("Changed launch method")
    if args.operation in ("predict", "score"):
        execute(args.operation)
    elif args.operation in ("audit", "verify"):
        report = audit()
        outcomes = token_files(args.online)
        if args.operation == "audit":
            save(POST, outcomes)
            save(GUARD, report)
        if read(POST) != outcomes or read(GUARD) != report:
            raise ValueError("Audit changed")
        print(outcomes["matching_word_roles"], len(report["attempts"]))
    else:
        print(sha(SPEC), reference())


if __name__ == "__main__":
    main()
