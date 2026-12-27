import argparse
import fcntl
import os
from datetime import UTC, datetime
from pathlib import Path

from decode_live_asr_study import Guard, LIMITS as ORIGINAL, MIB
from policy_reply_pilot import LOCK, OBSERVED, WORK, read, save, sha
from policy_reply_pilot.capture import LIMITS, inputs, monitor, observations

ACTIVE = LIMITS | {"available_gib": 7.4, "pressure_max": 1, "swap_growth_mib": 8}


def stop(sample, growth, peak, remaining):
    if sample.pressure != ACTIVE["pressure_max"]:
        return "pressure"
    if sample.available < ACTIVE["available_gib"] or sample.free < ACTIVE["swap_free_mib"]:
        return "headroom"
    if growth > ACTIVE["swap_growth_mib"]:
        return "swap_growth"
    if peak >= (ACTIVE["max_mib"] - 32) * MIB:
        return "memory_cap"
    if remaining < 3:
        return "deadline"


class ResumeGuard(Guard):
    active = False

    def start(self):
        super().start()
        self.active = True
        self.require()

    def observe(self, peak=0):
        if not self.active:
            return super().observe(peak)
        sample = self.slot.sample()
        self.slot.minimum_gb = min(self.slot.minimum_gb, sample.available)
        self.slot.minimum_swap_mib = min(self.slot.minimum_swap_mib, sample.free)
        self.low = min(self.low, sample.used)
        self.max_level = max(self.max_level, sample.pressure)
        self.growth = max(self.growth, sample.used - self.low)
        return stop(sample, self.growth, peak, self.remaining)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    os.environ.update(DECODE_LIVE_ASR_FROM=args.start, DECODE_LIVE_ASR_UNTIL=args.end)
    if LIMITS != ORIGINAL or read(LOCK)["limits"] != LIMITS:
        raise ValueError("Unrecognized original limits")
    guard = ResumeGuard()
    items = inputs()
    with (WORK / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prefix = len(observations(items, partial=True))
        if prefix < len(items):
            guard.start()
            record = {
                "start": args.start, "end": args.end, "initial": LIMITS, "active": ACTIVE, "prefix": prefix,
                "method": sha(Path(__file__)), "source": sha(LOCK), "prefix_digest": sha(OBSERVED) if prefix else None,
            }
            save(WORK / datetime.now(UTC).strftime("resume-%Y%m%d-%H%M%S.json"), record)
            monitor(guard)
        print("captured", len(observations(items)), sha(OBSERVED))


if __name__ == "__main__":
    main()
