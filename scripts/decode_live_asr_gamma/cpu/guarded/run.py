from __future__ import annotations

import argparse
import fcntl
import os
import re
import resource
import signal
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

import decode_live_asr_panel as panel
from spoken_reasoning import digest, write_json

from ... import study
from ...recovery import policy
from .. import design as d
from .. import report, run

ROOT = d.ROOT / "guarded"
ADJUSTMENT = ROOT / "adjustment.json"
SEAL = ROOT / "implementation.json"
JOURNAL = ROOT / "measurements.json"
SPEC = panel.read(ADJUSTMENT)
ORIGINAL = policy.LIMITS
LIMITS = ORIGINAL | SPEC["replace"]


def registration():
    d.confirm()
    if digest(d.SEAL) != SPEC["original_pilot"] or ORIGINAL != panel.read(d.SEAL)["guard"]:
        raise ValueError("Changed pre-adjustment registration")
    paths = [
        ADJUSTMENT,
        d.SEAL,
        Path("scripts/decode_live_asr_gamma/cpu/guarded/run.py"),
        *Path("tests/test_decode_live_asr_gamma/cpu/guarded").glob("test_*.py"),
    ]
    return {"files": {str(f): digest(f) for f in paths}, "limits": LIMITS | SPEC["add"], "prior": ORIGINAL}


def counters(vm):
    swapouts = vm.remaining[3]
    external_pages = vm.remaining[5] & 0xFFFFFFFF
    return external_pages * resource.getpagesize() / 2**30, swapouts


def reference():
    text = subprocess.run(
        ["vm_stat"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=3, check=True
    ).stdout
    pages = int(re.search(r"File-backed pages:\s+(\d+)", text)[1])
    outs = int(re.search(r"Swapouts:\s+(\d+)", text)[1])
    return pages * resource.getpagesize() / 2**30, outs


def additional_stop(backed, outs, growth, preflight):
    extra = SPEC["add"]
    if outs != extra["max_new_swapouts"]:
        return "swapouts"
    if backed < extra["file_backed_gib"]:
        return "file_backed"
    if preflight and growth > extra["max_preflight_growth_mib"]:
        return "unstable_swap"
    return None


class Guard(policy.Guard):
    def __init__(self):
        super().__init__()
        self.backed, self.baseline = reference()
        self.outs = self.baseline
        self.ready = False
        self.samples = 0
        self.stable = 0

    def observe(self, peak=0):
        reason = super().observe(peak)
        backed, self.outs = counters(self.slot.memory.stats)
        if self.samples == 0:
            if abs(self.backed - backed) > 0.25:
                return "kernel_counter_mismatch"
            self.first = monotonic()
        self.samples += 1
        self.backed = min(self.backed, backed)
        return reason or additional_stop(self.backed, self.outs - self.baseline, self.growth, not self.ready)

    def start(self):
        super().start()
        self.stable = monotonic() - self.first
        if self.stable < LIMITS["stable_s"]:
            raise SystemExit("Insufficient stability observations")
        self.ready = True

    def record(self):
        return {
            "observed": datetime.now(UTC).isoformat(),
            "samples": self.samples,
            "stable_s": self.stable,
            "available_gib": self.slot.minimum_gb,
            "pressure": self.max_level,
            "free_mib": self.slot.minimum_swap_mib,
            "growth_mib": self.growth,
            "min_file_backed_gib": self.backed,
            "initial_swapouts": self.baseline,
            "swapouts": self.outs,
        }


@contextmanager
def adjusted():
    original = policy.LIMITS
    policy.LIMITS = LIMITS
    try:
        yield
    finally:
        policy.LIMITS = original


def validate(records):
    previous = 0
    for position, (record, path) in enumerate(
        zip(records, [None, *[d.path(*case) for case in d.cases()]], strict=True)
    ):
        if (
            record["samples"] <= previous
            or record["stable_s"] < LIMITS["stable_s"]
            or record["initial_swapouts"] != records[0]["initial_swapouts"]
            or record["swapouts"] != record["initial_swapouts"]
            or record["min_file_backed_gib"] < SPEC["add"]["file_backed_gib"]
            or record["available_gib"] < LIMITS["available_gib"]
            or record["free_mib"] < LIMITS["swap_free_mib"]
            or record["pressure"] != LIMITS["pressure"]
            or not 0 <= record["growth_mib"] <= (LIMITS["swap_growth_mib"] if position else 0)
            or record["batch"] != (digest(path) if path else None)
            or not d.START <= datetime.fromisoformat(record["observed"]) < d.END
        ):
            raise ValueError("Invalid adjusted guard evidence")
        previous = record["samples"]


def verify():
    evidence = panel.read(JOURNAL)
    if evidence["amendment"] != digest(SEAL) or evidence["result"] != digest(d.RESULT):
        raise ValueError("Changed pilot adjustment or result")
    validate(evidence["observations"])
    report.verify()


def execute():
    d.authorize()
    if d.RESULT.exists():
        return verify()
    home = Path(SPEC["home"]).resolve(strict=True)
    if (
        Path.home() != home
        or panel.assets.CACHE.resolve(strict=True)
        != Path("out/decode/live_asr_pinned_55b601ea").resolve(strict=True)
        or (Path(os.environ["HF_HOME"]) / "hub").resolve(strict=True)
        != (home / ".cache/huggingface/hub").resolve(strict=True)
    ):
        raise SystemExit("Wrong CPU pilot model home")
    if JOURNAL.exists() or any(d.path(*case).exists() for case in d.cases()):
        raise SystemExit("Preserving first CPU observations")
    guard = Guard()
    guard.start()
    evidence = {"amendment": digest(SEAL), "observations": [guard.record() | {"batch": None}]}
    write_json(JOURNAL, evidence)
    print("Pilot guard adjustment", digest(SEAL), evidence["observations"][0], flush=True)
    for block, arm in d.cases():
        path = d.path(block, arm)
        try:
            run.batch(block, arm, guard)
        finally:
            evidence["observations"].append(
                guard.record() | {"batch": digest(path) if path.exists() else None}
            )
            write_json(JOURNAL, evidence)
    validate(evidence["observations"])
    panel.freeze(d.RESULT, report.collect())
    write_json(JOURNAL, evidence | {"result": digest(d.RESULT)})
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("seal", "run", "check"))
    action = parser.parse_args().action
    os.setpriority(os.PRIO_PROCESS, 0, LIMITS["nice"])
    if action == "seal":
        if JOURNAL.exists() or d.RESULT.exists() or (d.ROOT / "batches").exists():
            raise ValueError("Adjustment must precede all observations")
        panel.freeze(SEAL, registration())
    else:
        if registration() != panel.read(SEAL):
            raise ValueError("Changed pilot implementation")
        with adjusted():
            if action == "check":
                verify()
            else:
                signal.signal(signal.SIGTERM, study.stop)
                with panel.SEAL.open() as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    execute()
