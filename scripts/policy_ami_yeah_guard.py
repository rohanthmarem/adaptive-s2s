from __future__ import annotations

import argparse
import fcntl
import hashlib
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

from scripts import policy_ami_yeah as study

ROOT = study.floor.ROOT
CAPS = {"synthetic": (100, 90), "join": (120, 120)}
TEST = "test_policy_ami_yeah.py"
ADMISSION = study.PLAN.with_name("admission.json")
SOURCES = (
    "scripts/policy_ami_yeah.py",
    "scripts/policy_ami_yeah_guard.py",
    "scripts/reasoning_floor_data.py",
    "scripts/guard_spoken_reasoning.py",
    "scripts/spoken_reasoning.py",
    "scripts/spoken_reasoning_numbers.py",
    "scripts/synthesis_focus_guard.py",
    "scripts/synthesis_focus_slot.py",
    "tests/" + TEST,
    str(study.PLAN.relative_to(ROOT)),
    str(ADMISSION.relative_to(ROOT)),
)


def stop(*, initial, available, pressure, peak, cap, growth, outs, seconds, synthetic_allowance=False):
    if pressure != 1:
        return "pressure"
    threshold = 8 if synthetic_allowance and cap == 180 else 9
    if available < (threshold if initial else 7):
        return "headroom"
    if peak >= cap:
        return "memory"
    if growth > 0 or outs:
        return "swap"
    if seconds <= 3:
        return "deadline"
    return None


def occupied(command, rss_kib=0):
    name = Path(command.split()[0]).name.lower()
    if any(kind in name for kind in ("llama-server", "ffmpeg", "ollama", "whisper-cli", "mlx_lm")):
        return True
    if "colab" in name and re.search(r"\b(run|exec|launch)\b", command):
        return True
    if "python" in name or "pypy" in name:
        flags = ("scripts.", "scripts/", "--launch", "colab-pool run", "colab exec", "colab-pool exec",
                 "torch", "mlx", "train", "infer", "controller", "low_cpu.py", "renderer.py",
                 "meetings_mcp_entrypoint.py", "run_cremad_l4_remote.py")
        return rss_kib >= 100 * 1024 or any(flag in command for flag in flags)
    return False


def output(*command):
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, check=True,
                          timeout=2, text=True, errors="replace").stdout


def audit_host(listing, policy):
    helpers = policy["meetings_helpers"]
    groups = policy["remote_groups"]
    allowance = policy.get("remote_parent")
    if allowance is not None:
        study.require(allowance["maximum_mib"] == 390 and
                      sum(allowance["identity"] in group[:-1] for group in groups) == 1, "invalid remote allowance")
    remote_kib = 0
    expected = {row[0]: row for row in helpers}
    for group in groups:
        root = group[0][0]
        parent = group[0][1]
        for pin in group:
            study.require(pin[0] not in expected and pin[1] == parent and pin[2] == root, "invalid chain")
            expected[pin[0]] = pin
            parent = pin[0]
    seen = {}
    for line in listing.splitlines():
        parts = line.split(None, 6)
        if not parts:
            continue
        study.require(len(parts) == 7, "incomplete process inventory")
        study.require(all(piece.isdecimal() for piece in (*parts[:3], parts[5])), "invalid process fields")
        pid, parent, pgid = map(int, parts[:3])
        if pid == os.getpid():
            continue
        state, cpu, rss, command = parts[3:]
        study.require(pid not in seen, "repeated process")
        seen[pid] = parent, pgid
        if pid in expected:
            name = Path(command.split()[0]).name.lower()
            fingerprint = hashlib.sha256(command.encode()).hexdigest()
            study.require(expected[pid] == [pid, parent, pgid, name, fingerprint], f"changed_process_{pid}")
            if allowance is not None and expected[pid] == allowance["identity"]:
                remote_kib = int(rss)
                fits = remote_kib <= allowance["maximum_mib"] * 1024
            else:
                fits = int(rss) < 100 * 1024
            study.require(state[0] in "SI" and re.fullmatch(r"0(?:\.0+)?", cpu) and fits,
                          f"active_process_{pid}")
        else:
            study.require(not occupied(command, int(rss)), f"other_controller_{pid}")
    study.require(seen, "missing_process_inventory")
    complete = []
    for group in groups:
        root = group[0][0]
        members = {pin[0] for pin in group}
        present = {pid for pid, (parent, pgid) in seen.items()
                   if pgid == root or pid in members or parent in members}
        study.require(not present or present == members, f"changed_group_{root}")
        if present:
            complete.append(root)
    status = {"helpers": sum(pin[0] in seen for pin in helpers), "groups": complete}
    if allowance is not None:
        status["remote_parent_kib"] = remote_kib
    return status


def check_host(policy):
    listing = output("/bin/ps", "-axww", "-o", "pid=,ppid=,pgid=,stat=,%cpu=,rss=,command=")
    return audit_host(listing, policy)


def verify(freeze):
    study.require(re.fullmatch("[0-9a-f]{40}", freeze), "commit")
    tree = output("git", "ls-tree", freeze, "--", *SOURCES)
    files = {}
    for line in tree.splitlines():
        header, name = line.split("\t")
        mode, kind, expected = header.split()
        path = ROOT / name
        study.require(mode in ("100644", "100755") and kind == "blob" and path.resolve() == path, "source file")
        data = path.read_bytes()
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        study.require(actual == expected, "unfrozen source")
        files[name] = hashlib.sha256(data).hexdigest()
    study.require(set(files) == set(SOURCES), "incomplete source freeze")
    return files


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def utc(value):
    dt = datetime.fromisoformat(value)
    study.require(dt.tzinfo == UTC, "UTC timestamp required")
    return dt.timestamp()


class Guard:
    synthetic_allowance = False

    def __init__(self, cap, end, record, policy):
        sys.path.insert(0, str(ROOT / "scripts"))
        from guard_spoken_reasoning import environment, usage
        from synthesis_focus_slot import Slot

        os.environ.update(environment())
        os.setpriority(os.PRIO_PROCESS, 0, 19)
        self.cap = cap
        self.end = end
        self.usage = usage
        self.slot = Slot()
        self.record = record
        self.policy = policy
        self.active = self.busy = False
        self.next_scan = 0
        self.low = float("inf")
        self.record.update(peak_mib=0, minimum_gib=1000, growth_mib=0, samples=0, scans=0)
        vm = output("/usr/bin/vm_stat")
        self.initial = int(re.search(r"^Swapouts:\s+(\d+)", vm, re.M)[1])

    def check(self, *_):
        if self.busy:
            return
        self.busy = True
        try:
            sample = self.slot.sample()
            stats = self.slot.memory.stats
            available = (stats.free + stats.inactive) * resource.getpagesize() / 2**30
            own = self.usage(os.getpid())
            cost = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, own.resident_bytes,
                       own.physical_bytes, own.peak_physical_bytes)
            peak = (cost + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 2**20
            self.low = min(self.low, sample.used)
            out = self.record
            out["samples"] += 1
            out["peak_mib"] = max(out["peak_mib"], peak)
            out["minimum_gib"] = min(out["minimum_gib"], available)
            out["growth_mib"] = max(out["growth_mib"], sample.used - self.low)
            out["swapouts"] = stats.remaining[3] - self.initial
            out["pressure"] = sample.pressure
            reason = stop(initial=not self.active, available=available, pressure=sample.pressure,
                          peak=out["peak_mib"], cap=self.cap, growth=out["growth_mib"],
                          outs=out["swapouts"], seconds=self.end - time.time(),
                          synthetic_allowance=self.synthetic_allowance)
            if reason:
                out["stop"] = reason
                raise SystemExit(reason)
            if time.monotonic() >= self.next_scan:
                current = check_host(self.policy)
                history = out.setdefault("host_states", [])
                if not history or history[-1] != current:
                    history.append(current)
                out["scans"] += 1
                self.next_scan = time.monotonic() + 1
        finally:
            self.busy = False

    def ready(self):
        started = time.monotonic()
        self.check()
        for _ in range(25):
            time.sleep(0.2)
            self.check()
        self.record["stable_seconds"] = time.monotonic() - started
        self.active = True


def synthetic():
    sys.path.insert(0, str(ROOT / "tests"))
    suite = unittest.defaultTestLoader.loadTestsFromName(Path(TEST).stem)
    result = unittest.TextTestRunner(failfast=True).run(suite)
    study.require(result.wasSuccessful() and result.testsRun and not result.skipped, "synthetic failure")
    study.require(not {"torch", "numpy", "onnxruntime", "transformers"} & sys.modules.keys(), "unexpected dependency")
    return {"passed": result.testsRun}


def prior_stop(policy):
    previous = (study.OUT / "synthetic.json").read_bytes()
    data = json.loads(previous)
    study.require(data["stage"] == "synthetic" and not data["ok"] and "result" not in data
                  and data["freeze"] == policy["previous_freeze"] and data["stop"] == policy["previous_stop"]
                  and data["finished"] == policy["previous_finished"], "changed first admission")
    return hashlib.sha256(previous).hexdigest()


def run(stage, freeze, start, end):
    cap, limit = CAPS[stage]
    study.require(Path.cwd() == ROOT and sys.platform == "darwin" and sys.flags.no_site, "Mac stdlib only")
    study.require(start <= time.time() < end - 10 and end - start <= limit, "outside reservation")
    study.OUT.mkdir(parents=True, exist_ok=True)
    raw = ADMISSION.read_bytes()
    policy = json.loads(raw)
    revision = policy["revision"]
    study.require(re.fullmatch(r"host[0-9]+", revision), "invalid admission")
    record = {"stage": stage, "freeze": freeze, "started": now(), "from": start, "until": end,
              "cap_mib": cap, "ok": False, "revision": revision}
    path = study.OUT / f"{stage}.{revision}.json"
    with (study.OUT / "study.lock").open("a") as lock, path.open("x") as receipt:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check = Guard(cap, end, record, policy)
            check.ready()
            signal.signal(signal.SIGALRM, check.check)
            signal.setitimer(signal.ITIMER_REAL, 0.08, 0.08)
            record["sources"] = verify(freeze)
            study.require(record["sources"][str(ADMISSION.relative_to(ROOT))] == hashlib.sha256(raw).hexdigest(),
                          "changed admission")
            record["previous_sha256"] = prior_stop(policy)
            if stage == "join":
                previous = json.loads((study.OUT / f"synthetic.{revision}.json").read_bytes())
                study.require(previous["ok"] and previous["freeze"] == freeze
                              and previous["previous_sha256"] == record["previous_sha256"]
                              and previous["sources"] == record["sources"], "need successful matching checks")
                result = study.census()
            else:
                result = synthetic()
            check.next_scan = 0
            check.check()
            signal.setitimer(signal.ITIMER_REAL, 0)
            record["result"] = result
            record["ok"] = True
        except BaseException as exc:
            record["error"] = type(exc).__name__
            if isinstance(exc, (ValueError, SystemExit)):
                record["stop"] = str(exc)[:88]
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            record["finished"] = now()
            print(json.dumps(record, sort_keys=True, allow_nan=False), file=receipt)
            print(json.dumps({k: v for k, v in record.items() if k != "sources"}, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=CAPS)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--start", type=utc, required=True)
    parser.add_argument("--end", type=utc, required=True)
    run(**vars(parser.parse_args()))
