from __future__ import annotations

import ctypes
import errno
import json
import os
import re
import resource
import signal
import subprocess
from contextlib import suppress
from copy import deepcopy
from time import monotonic
from unittest.mock import patch

from decode_live_asr_encoder_cache import guard
from decode_live_asr_encoder_cache.continuation import RESERVE, StatusGuard
from guard_spoken_reasoning import THREAD_LIMITS

LOCAL = re.compile(
    r"llama-server|llama-cli|ollama|vllm|mlx_lm|mlx\.|whisper|ffmpeg|torchrun|diffusers|"
    r"comfy|pytest|train[_/.]|eval[_/.]|decode_live_asr|[ /]scripts[./]"
)


class Thermal:
    def __init__(self):
        self.foundation = ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        ptr = ctypes.c_void_p
        for fn in (objc.objc_getClass, objc.sel_registerName):
            fn.restype = ptr
            fn.argtypes = [ctypes.c_char_p]
        invoke = ctypes.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", objc))
        self.read = ctypes.CFUNCTYPE(ctypes.c_long, ptr, ptr)(("objc_msgSend", objc))
        self.info = invoke(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
        self.selector = objc.sel_registerName(b"thermalState")
        if not self.info or not self.selector:
            raise SystemExit("thermal_unavailable")

    def state(self):
        return self.read(self.info, self.selector)


def controllers(spec, listing):
    found = {}
    for line in listing.splitlines():
        pid, ppid, cpu, command = line.split(None, 3)
        if int(pid) in found or float(cpu) != 0:
            raise SystemExit("remote_controller_active")
        found[int(pid)] = int(ppid), command.strip()
    verified = {}
    for identity in spec:
        parent = identity["parent"]
        child = identity["child"]
        if parent not in found and child not in found:
            continue
        if parent not in found or child not in found or found[parent][1] != identity["command"]:
            raise SystemExit("remote_controller_mismatch")
        prefix = identity["child_prefix"].split()
        if found[child][0] != parent or found[child][1].split()[:len(prefix)] != prefix:
            raise SystemExit("remote_child_mismatch")
        verified[parent] = found[parent][1]
        verified[child] = found[child][1]
    if found.keys() != verified.keys():
        raise SystemExit("unexpected_controller")
    return verified


def classify(processes, verified):
    categories = []
    for item in processes:
        pid = item["pid"]
        if pid in (os.getpid(), os.getppid()):
            continue
        command = item["command"].strip()
        if pid in verified:
            if command != verified[pid][:140].strip() or item["cpu_pct"] != 0:
                raise SystemExit("observed_controller_mismatch")
            category = "remote_controller"
        elif LOCAL.search(command.lower()) or item["cpu_pct"] >= 15:
            category = "local_workload"
        else:
            category = "other"
        categories.append({"category": category, "rss_mib": item["rss_mb"], "cpu_pct": item["cpu_pct"]})
    return categories


class Watch(StatusGuard):
    def __init__(self, spec, deadline, record):
        super().__init__(spec["guard"], deadline, record)
        self.identities = spec["controllers"]
        self.thermal = Thermal()
        self.record["processes"] = {}

    def preflight(self):
        super().preflight()
        self.record["preflight"] = deepcopy(self.record["preflight"])

    def check(self):
        stamp = super().check()
        state = self.thermal.state()
        self.record["thermal_max"] = max(self.record.get("thermal_max", state), state)
        if state != 0:
            raise SystemExit("thermal_state")
        return stamp

    def measure(self, proc, stage):
        if not self.members(proc.pid):
            if proc.poll() is None:
                raise SystemExit("missing_process_group")
            return
        if stage not in {"status", "ps", "sme", "compile", "link", "ps_final"}:
            guard.Guard.measure_group(self, proc)
            return
        original = guard.usage

        def read(pid):
            try:
                return original(pid)
            except PermissionError as exc:
                if exc.errno == errno.EACCES:
                    raise PermissionError(errno.EPERM, "restricted_child") from exc
                raise

        with patch.object(guard, "usage", read):
            self.measure_group(proc)

    def capture(self, stage, command, timeout):
        runtime = dict(os.environ)
        if stage not in {"tests"}:
            runtime.pop("PYTHONPATH", None)
        runtime.update(dict.fromkeys(THREAD_LIMITS, "1"))
        runtime.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
            TOKENIZERS_PARALLELISM="false", CMAKE_BUILD_PARALLEL_LEVEL="1", MAKEFLAGS="-j1",
        )
        self.fallback = {
            "eperm": 0, "ps_calls": 0, "group_rss_peak_bytes": 0, "peak_members": 0,
            "reaped": 0, "ps_reserve_bytes": RESERVE, "child_high_water_bytes": 0,
        }
        processes = self.record["processes"]
        if stage in processes:
            raise SystemExit("duplicate_launch")
        entry = processes[stage] = {"monitor": self.fallback}
        self.live = False
        self.check()
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = monotonic()
        proc = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, env=runtime, text=True,
        )
        self.live = stage not in {"status", "ps", "ps_final"}
        try:
            while True:
                try:
                    output, errors = proc.communicate(timeout=0.04)
                    break
                except subprocess.TimeoutExpired as partial:
                    if stage == "pilot" and partial.output:
                        marker = b"activity " if isinstance(partial.output, bytes) else "activity "
                        entry["activity_records_seen"] = partial.output.count(marker)
                    self.measure(proc, stage)
                    self.check()
                    if monotonic() - start >= timeout:
                        raise SystemExit(stage + "_timeout")
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=2)
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            entry.update(
                wall_s=monotonic() - start, exit=proc.returncode,
                children_cpu_s=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
                cumulative_children_peak_bytes=after.ru_maxrss,
            )
            self.check()
        if entry["wall_s"] > timeout:
            raise SystemExit(stage + "_timeout")
        absent = stage in {"ps", "ps_final"} and proc.returncode == 1 and not output.strip() and not errors.strip()
        if proc.returncode and not absent:
            if stage in {"tests", "sme", "compile", "link", "pilot"}:
                entry["error"] = errors.strip()[-1800:]
                if stage == "pilot":
                    entry["last_stage"] = next((
                        line[:120] for line in reversed(output.splitlines()) if not line.startswith("arm ")
                    ), None)
                    entry["completed_cases"] = output.count("activity ")
            raise SystemExit(stage + "_failed")
        return output, errors

    def verify_remote(self, stage):
        pids = ",".join(str(task[key]) for task in self.identities for key in ("parent", "child"))
        listing, _ = self.capture(stage, ["/bin/ps", "-ww", "-p", pids, "-o", "pid=,ppid=,pcpu=,command="], 3)
        result = controllers(self.identities, listing)
        self.record[stage + "_verified"] = len(result) // 2
        return result

    def status(self):
        output, _ = self.capture("status", ["colab-pool", "status", "--json"], 15)
        info = json.loads(output)
        host = info["host"]
        accounts = [
            {"status": a["status"], "assignments": a["active_assignments"],
             "hardware": [s["hardware"] for s in a["sessions"]]} for a in info["accounts"]
        ]
        self.record.update(remote=accounts, status_available_gib=host["ram_available_gb"])
        if len(accounts) != 2 or host["ram_available_gb"] < self.spec["free_inactive_gib"][0]:
            raise SystemExit("incomplete_or_low_status")
        verified = self.verify_remote("ps")
        local = classify(host["active_compute_procs"], verified)
        self.record["local"] = local
        print("status", accounts, local, "available", host["ram_available_gb"], flush=True)
        if any(c["category"] == "local_workload" for c in local):
            raise SystemExit("local_workload")
