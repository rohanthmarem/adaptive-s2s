from __future__ import annotations

import errno
import hashlib
import json
import resource
import subprocess
from pathlib import Path

from . import __main__ as primary
from .guard import Guard

ROOT = primary.ROOT.with_name("encoder_cache_status_continuation")
RESERVE = 32 * 2**20


class StatusGuard(Guard):
    def status(self):
        self.fallback = {
            "eperm": 0, "ps_calls": 0, "group_rss_peak_bytes": 0, "peak_members": 0, "reaped": 0,
            "ps_reserve_bytes": RESERVE, "child_high_water_bytes": 0,
        }
        self.record["status_monitor"] = self.fallback
        return super().status()

    def measure_group(self, proc):
        stats = self.fallback
        if not stats["eperm"]:
            try:
                return super().measure_group(proc)
            except PermissionError as error:
                if error.errno != errno.EPERM:
                    raise
                stats["eperm"] += 1
                stats["group_rss_peak_bytes"] = self.record["status_peak_bytes"]
        members = set(self.members(proc.pid))
        if not members:
            if proc.poll() is None:
                raise SystemExit("missing_status_group")
            return
        prev = self.record["status_peak_bytes"]
        self.record["status_peak_bytes"] = max(prev, stats["group_rss_peak_bytes"] + RESERVE)
        self.check()
        stats["ps_calls"] += 1
        info = subprocess.run(
            ["/bin/ps", "-p", ",".join(map(str, sorted(members))), "-o", "pid=,pgid=,rss=,state="],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=2,
        )
        children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        stats["child_high_water_bytes"] = max(stats["child_high_water_bytes"], children)
        observed = {}
        remaining = set(self.members(proc.pid))
        stats["peak_members"] = max(stats["peak_members"], len(members))
        stats["reaped"] += len(members - remaining)
        for line in info.stdout.splitlines():
            pid_s, group_s, rss, state = line.split()
            pid, group = int(pid_s), int(group_s)
            if pid not in members or group != proc.pid or pid in observed:
                raise SystemExit("invalid_status_group")
            if rss.isdecimal() and int(rss) > 0:
                observed[pid] = 1024 * int(rss)
            elif state.startswith("Z") or pid not in remaining:
                observed[pid] = 0
            else:
                raise SystemExit("invalid_status_rss")
        if info.returncode not in (0, 1) or (members & remaining) - observed.keys() or (info.returncode and observed):
            raise SystemExit("incomplete_status_rss")
        peak = max(stats["group_rss_peak_bytes"], sum(observed.values()))
        stats["group_rss_peak_bytes"] = peak
        self.record["status_peak_bytes"] = max(prev, peak + max(RESERVE, children))


def main():
    protocol = ROOT / "protocol.json"
    spec = json.loads(protocol.read_bytes())
    extra = spec.pop("continuation")
    prior = json.loads(primary.PROTOCOL.read_bytes())
    for name, expected in extra["receipts"].items():
        if hashlib.sha256((primary.ROOT / name).read_bytes()).hexdigest() != expected:
            raise SystemExit("Changed primary evidence")
    failure = json.loads(primary.RESULT.read_bytes())
    if (
        not failure["interrupted"] or failure["eligible"] is not None or failure["stop"] != "PermissionError"
        or failure["graph"] or failure["clocks"] or failure["guard"]["status_exit"] != -9
        or extra["ps_reserve_bytes"] != RESERVE
    ):
        raise SystemExit("Unexpected primary stage")
    filename = str(Path(__file__).resolve().relative_to(Path.cwd()))
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != spec["source_sha256"].pop(filename):
        raise SystemExit("Changed status wrapper")
    if spec != prior | {
        "utc": ["2026-12-28T14:14:00+00:00", "2026-12-28T14:16:00+00:00"],
        "command": prior["command"].replace(" </dev/null", ".continuation </dev/null"),
    }:
        raise SystemExit("Changed scientific or resource registration")
    primary.ROOT = ROOT
    primary.PROTOCOL = protocol
    primary.ATTEMPT = ROOT / "attempt.json"
    primary.RESULT = ROOT / "result.json"
    primary.Guard = StatusGuard
    primary.run()


if __name__ == "__main__":
    main()
