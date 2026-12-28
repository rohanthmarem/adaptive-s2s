import os
import re
import resource
import subprocess
import sys
import time

from scripts.policy_ground_capture import append
from scripts.policy_ground_inputs import canonical, parse, require


def safe(sample, peak, swapouts, growth, seconds, initial=False):
    if sample.pressure != 1:
        return "pressure"
    if sample.available < (8 if initial else 5) or peak > 5200:
        return "memory"
    if sample.free < 800 or swapouts or growth > 0:
        return "swap"
    if seconds <= (15 if initial else 3):
        return "deadline"


def verify(raw, count, limit, binding):
    events = [parse(line) for line in raw.splitlines()]
    require(events and events[0]["phase"] == "fit" and not events[0]["stop"]
            and not events[0]["status"], "No successful fit")
    cursor = previous = 0
    for i, event in enumerate(events):
        require(
            event["registration"] == binding["registration"]
            and event["phase"] == ("capture" if i else "fit")
            and previous <= event["started"] <= event["ended"] <= event["until"]
            and event["from"] == cursor <= event["to"] <= cursor + (limit if i else 0),
            "Resource sequence changed",
        )
        if not event["status"] and not event["stop"]:
            require(
                event["before_gib"] >= 8 and event["available_gib"] >= 5
                and event["free_swap_mib"] >= 800 and event["pressure_ok"]
                and event["peak_mib"] <= 5200 and event["growth_mib"] == event["swapouts"] == 0,
                "Invalid guard receipt",
            )
        cursor = event["to"]
        previous = event["ended"]
    require(cursor == count, "Incomplete guard record")


class Window:
    def __init__(self, until, binding):
        from guard_spoken_reasoning import preflight
        from synthesis_focus_slot import Slot

        self.until = min(until.timestamp(), time.time() + 420)
        require(self.until - time.time() > 15, "Expired window")
        preflight()
        self.binding = binding
        self.slot = Slot()
        self.low = self.slot.sample().used
        self.initial_swaps = self.slot.memory.stats.remaining[3]
        stats = subprocess.check_output(["vm_stat"], text=True, stdin=subprocess.DEVNULL, timeout=3)
        match = re.search(r"^Swapouts:\s+(\d+)", stats, re.MULTILINE)
        require(match and int(match[1]) == self.initial_swaps, "Unverified swapout counter")

    def batch(self, lock, phase, cursor, path):
        from guard_spoken_reasoning import environment, usage

        start = time.time()
        first = self.slot.sample()
        self.low = min(self.low, first.used)
        available, free, peak, growth = first.available, first.free, 0, first.used - self.low
        swaps = self.slot.memory.stats.remaining[3] - self.initial_swaps
        reason = safe(first, peak, swaps, growth, self.until - start, True)
        require(not reason, f"Preflight stopped for {reason}")
        ok = True
        before = cursor()
        env = environment() | {"FOCUS_PARENT": f"{os.getpid()},{lock.fileno()}"}
        child = subprocess.Popen(
            [sys.executable, "-B", "-u", "-m", "scripts.policy_focus_capture", "worker", phase],
            env=env, stdin=subprocess.DEVNULL, pass_fds=(lock.fileno(),),
        )

        def inspect():
            nonlocal available, free, growth, swaps, ok
            sample = self.slot.sample()
            self.low = min(self.low, sample.used)
            available = min(available, sample.available)
            free = min(free, sample.free)
            ok &= sample.pressure == 1
            growth = max(growth, sample.used - self.low)
            swaps = self.slot.memory.stats.remaining[3] - self.initial_swaps
            return safe(sample, peak, swaps, growth, self.until - time.time())

        try:
            while child.poll() is None:
                try:
                    stats = usage(child.pid)
                except OSError:
                    if child.poll() is not None:
                        break
                    raise
                peak = max(peak, max(stats.resident_bytes, stats.physical_bytes,
                                     stats.peak_physical_bytes) / 2**20)
                reason = inspect()
                if reason:
                    break
                try:
                    child.wait(timeout=0.045)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=2)
            peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20)
            final = inspect()
            event = {
                "registration": self.binding["registration"], "phase": phase,
                "from": before, "to": cursor(), "started": start, "ended": time.time(),
                "until": self.until, "peak_mib": peak, "pressure_ok": ok, "before_gib": first.available,
                "available_gib": available, "free_swap_mib": free, "growth_mib": growth,
                "swapouts": swaps, "stop": reason or final, "status": child.returncode,
            }
            append(path, event)
            print(canonical(event), flush=True)
        require(not event["stop"] and not child.returncode, "Stopped. Preserve reservations")
