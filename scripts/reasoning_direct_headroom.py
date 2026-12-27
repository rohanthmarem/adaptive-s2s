from __future__ import annotations

import fcntl
import math
import os
import subprocess
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from reasoning_direct_store import ROOT, RULES, committed, file_hash, read, require
from v6_call_host import check as host_check, sample as host_sample

START = datetime(2026, 12, 27, 16, 15, tzinfo=UTC)
END = datetime(2026, 12, 27, 16, 23, tzinfo=UTC)
LIMITS = {
    "launch_free_inactive_mib": 10800, "launch_free_pct": 63, "launch_backing_mib": 6800,
    "launch_swap_free_mib": 900, "stable_s": 6, "live_free_inactive_mib": 4800, "live_free_pct": 34,
    "live_swap_free_mib": 800, "pressure": 1, "swap_growth_mib": 8, "swapouts": 0,
    "peak_mib_exclusive": 12288,
}


def window(phase, now, until):
    require(phase == "dev" and START <= now < END and until == END, "Outside development authorization")


def authorize(study, phase, until):
    if until != END:
        from reasoning_direct_resume import continuation
        return Headroom(continuation(study, phase, until, verify_inputs(study)))
    window(phase, datetime.now(UTC), until)
    return Headroom(verify_inputs(study))


def verify_inputs(study):
    path = study.public("dev_headroom")
    correction = study.public("dev_headroom_correction")
    for target in (
        path, correction, study.public("dev_plan"), study.public("dev_renderer_receipt"), RULES,
        ROOT / "scripts/reasoning_direct_headroom.py", ROOT / "scripts/reasoning_direct_native.py",
        ROOT / "tests/test_reasoning_direct_headroom.py",
    ):
        committed(target)
    rules = read(path)
    revision = read(correction)
    limits = rules["limits"].copy()
    require(revision["previous_sha256"] == file_hash(path) and limits.pop("launch_free_inactive_gib") == 11.3
            and revision["phase"] == "dev", "Incorrect development authorization")
    limits["launch_free_inactive_mib"] = revision["launch_free_inactive_mib"]
    require(limits == LIMITS and rules["phase"] == "dev"
            and datetime.fromisoformat(rules["start_utc"]) == START
            and datetime.fromisoformat(rules["end_utc"]) == END
            and rules["original_execution_sha256"] == file_hash(RULES), "Development guard drift")
    plan = study.report("dev_plan", ("dev_asr",))["aggregate"]
    receipt = read(study.public("dev_renderer_receipt"))
    require(plan["requests"] == plan["verified"] == 96 and plan["status"] == {"ready": 96}
            and receipt["candidate_unchanged"] is True and receipt["attempt"]["ok"] is True
            and receipt["attempt"]["receipt_sha256"] == rules["plan_sha256"] == file_hash(study.public("dev_plan")),
            "Missing exact development parity")
    return file_hash(correction)


def exclusive(lines, own_pid):
    for line in lines.splitlines():
        if not line.strip():
            continue
        pid, rss, cpu, command = line.split(None, 3)
        if int(pid) in (os.getpid(), own_pid):
            continue
        name = Path(command).name.lower()
        heavy = (name == "ffmpeg" or "python" in name) and int(rss) >= 120 * 1024 and float(cpu) >= 1
        require(name not in {"llama-server", "inkling", "inkling-opening", "mlx_lm", "whisper-cli"}
                and not heavy, "Competing local workload")


def thresholds(first, current, loading):
    require(all(math.isfinite(current[k]) and current[k] >= 0
                for k in ("pressure", "out", "budget", "ram", "backing", "free_pct", "swap_mib")),
            "Invalid host statistics")
    host_check(first, current, loading)
    ram = LIMITS["launch_free_inactive_mib"] if loading else LIMITS["live_free_inactive_mib"]
    budget = LIMITS["launch_swap_free_mib"] if loading else LIMITS["live_swap_free_mib"]
    require(current["ram"] >= ram and current["budget"] >= budget and current["out"] == first["out"]
            and current["free_pct"] >= (LIMITS["launch_free_pct"] if loading else LIMITS["live_free_pct"])
            and (not loading or current["backing"] >= LIMITS["launch_backing_mib"]),
            "Insufficient native development headroom")


def released(children, locks):
    for child in children:
        require(child.poll() is not None, "Native child not reaped")
        try:
            os.kill(child.pid, 0)
        except ProcessLookupError:
            continue
        raise RuntimeError("Native PID still present")
    with ExitStack() as stack:
        for path in locks:
            handle = stack.enter_context(path.open("r+"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return {"reaped": len(children), "locks_verified": len(locks)}


class Headroom:
    def __init__(self, authorization):
        self.authorization = authorization
        self.first = None
        self.last = None
        self.children = []

    def check(self, record, stats, free, proc, loading):
        available = (stats.free + stats.inactive) * os.sysconf("SC_PAGE_SIZE") / 2**20
        minima = record.setdefault("launch" if loading else "live", {})
        minima["free_inactive_mib"] = min(minima.get("free_inactive_mib", available), available)
        require(available >= (LIMITS["launch_free_inactive_mib"] if loading
                              else LIMITS["live_free_inactive_mib"])
                and free >= (LIMITS["launch_swap_free_mib"] if loading else LIMITS["live_swap_free_mib"]),
                "Free and inactive pages or free swap below floor")
        if not loading and self.last is not None and time.monotonic() - self.last < 0.4:
            return
        current = host_sample()
        if self.first is None:
            self.first = current
        for key in ("ram", "backing", "budget", "free_pct"):
            minima[key] = min(minima.get(key, current[key]), current[key])
        record["min_free_pct"] = min(record["min_free_pct"], current["free_pct"])
        thresholds(self.first, current, loading)
        processes = subprocess.check_output(
            ["ps", "-axo", "pid=,rss=,%cpu=,comm="], stdin=subprocess.DEVNULL, text=True, timeout=2,
        )
        exclusive(processes, proc.pid if proc else None)
        self.last = time.monotonic()

    def finish(self, record):
        record["authorization_sha256"] = self.authorization
        record["children"] = [{"pid": child.pid, "returncode": child.poll()} for child in self.children]

    def confirm_release(self, study):
        locks = [study.root / "study.lock"]
        if self.children:
            locks.append(Path.home() / ".cache/adaptive-s2s/local-llm-gpu.lock")
        print(released(self.children, locks), flush=True)
