from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REGISTRATION = Path("experiments/decode/d18/shadow.r2.admission.archive.json")
NATIVE = re.compile(
    r"llama-.+|whisper-.+|mlx_lm(?:\..*)?|mlx_audio(?:\..*)?|colab(?:-pool|-cli)?|torchrun|"
    r"accelerate|agentkit|pytest|ffmpeg|train|s2s|inkling-duplex"
)
RUNNER = re.compile(r"python(?:\d+(?:\.\d+)*)?|pypy\d*|uv|uvx|jupyter|daemon-run")
CONTROLLER = re.compile(
    r"(?:^|[ /\t])(?:colab-pool|google-colab-cli|colab(?:-cli)?|run_v6_\w+)(?:[ /.\t]|$)|(?:^|\s)--launch(?:\s|$)"
)
JOB = re.compile(
    r"(?:^|[ /\t])(?:scripts[/.](?:run_|v6_|local_gpu|decode_|train|live_|profile_|benchmark_|measure_|"
    r"test_|evaluate_|evaluate\.|inference|finetune)|inkling_duplex|adaptive_s2s|llama[-_.]|mlx_lm|mlx_audio|"
    r"torchrun|accelerate|vllm|transformers\.|whisper[-_.]|speech[-_]benchmark|pytest\b|agentkit\b|ffmpeg\b|"
    r"(?:train|finetun\w*|inference|benchmark|decode|quantize|evaluate)(?:[_./]|$))"
)


def read(*args):
    return subprocess.check_output(args, timeout=3, text=True)


def memory():
    raw = read("/usr/bin/vm_stat")
    page = int(re.search(r"page size of (\d+)", raw)[1]) / 2**30
    stats = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)", raw, re.M)}
    free = stats["Pages free"] * page
    backed = stats["File-backed pages"] * page
    swap = read("/usr/sbin/sysctl", "-n", "vm.swapusage")
    return {
        "free_gib": free, "backed_gib": backed, "free_inactive_gib": free + stats["Pages inactive"] * page,
        "free_plus_backed_gib": free + backed, "swapouts": stats["Swapouts"],
        "free_swap_mib": float(re.search(r"free\s*=\s*([0-9.]+)M", swap)[1]),
        "swap_used_mib": float(re.search(r"used\s*=\s*([0-9.]+)M", swap)[1]),
        "pressure": int(read("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")),
    }


def worker(command, state):
    first = command.split(None, 1)[0].split("/")[-1].lower()
    if NATIVE.fullmatch(first):
        return "compute"
    if not RUNNER.fullmatch(first):
        return None
    if CONTROLLER.search(command):
        return "controller"
    if JOB.search(command):
        return "experiment"
    if state == "R" and re.search(r" (?:-[mc] |[^ ]+\.py(?: |$))", command):
        return "active_job"
    return None


def processes():
    rows = {}
    for row in read("/bin/ps", "-axww", "-o", "pid=,ppid=,pgid=,state=,pcpu=,rss=,command=").splitlines():
        pid, ppid, pgid, state, cpu, rss, command = row.strip().split(None, 6)
        if int(pid) != os.getpid():
            rows[int(pid)] = (int(ppid), int(pgid), state, float(cpu), int(rss), command.strip())
    return rows


def verify_chain(links, rows, idle_rss_kib, issues):
    if not any(link["pid"] in rows for link in links):
        return
    for link in links:
        pid = link["pid"]
        if pid not in rows:
            issues.append([pid, "missing_link"])
            continue
        parent, group, state, cpu, rss, command = rows[pid]
        arg = command.encode()
        actual = parent, group, state[0], cpu, len(arg), hashlib.sha256(arg).hexdigest()
        expected = link["ppid"], link["pgid"], "S", 0.0, link["bytes"], link["sha256"]
        if actual != expected or ("state" in link and state != link["state"]):
            issues.append([pid, "changed_link"])
        elif not 0 < rss <= link["max_rss_kib"]:
            issues.append([pid, "controller_rss"])
        else:
            idle_rss_kib[pid] = rss


def classify(spec, rows):
    chains = (spec["chain"], (spec["archive"],))
    pins = {link["pid"] for chain in chains for link in chain}
    groups = {link["pgid"] for chain in chains for link in chain}
    idle_rss_kib = {}
    issues = []
    for chain in chains:
        verify_chain(chain, rows, idle_rss_kib, issues)
    for pid, (parent, group, state, _, _, cmd) in rows.items():
        if pid in pins:
            continue
        if pid in spec["retired_pids"] or group in spec["retired_groups"] or parent in pins or group in groups:
            issues.append([pid, "unapproved_chain"])
            continue
        reason = worker(cmd, state[0])
        if reason:
            issues.append([pid, reason])
    return idle_rss_kib, issues


def run(pin):
    raw = REGISTRATION.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("registration")
    spec = json.loads(raw)
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != spec["readiness_sha256"]:
        raise ValueError("source")
    before = memory()
    matched, issues = classify(spec, processes())
    after = memory()
    ok = not issues and before["swapouts"] == after["swapouts"] and before["swap_used_mib"] >= after["swap_used_mib"]
    for readout in (before, after):
        ok = (ok and readout["pressure"] == 1 and readout["free_inactive_gib"] >= 8
              and readout["free_plus_backed_gib"] >= 4.75 and readout["free_swap_mib"] >= 800)
    print(json.dumps(dict(ok=ok, before=before, after=after, idle_rss_kib=matched, issues=issues)))
    return 0 if ok else 75


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1]))
