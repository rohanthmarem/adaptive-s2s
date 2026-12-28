from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from decode_kernels.__main__ import digest, now
from decode_kernels.analysis import valid
from decode_prefill import __main__ as prior
from decode_prefill_dispatch.verify import checks
from decode_qwen_pair_guard import write

ROOT = Path("experiments/decode/qwen_conv/d16b/checks")


class Watch(prior.Watch):
    def capture(self, stage, command, timeout):
        if stage not in ("ps", "ps_final"):
            return super().capture(stage, command, timeout)
        first = self.identities[0]
        shell = first["shell"]
        required = {first[key] for key in ("shell", "parent", "child", "client")}
        query = [*command[:3], f"{shell},{command[3]}", "-o", "pid=,ppid=,pgid=,pcpu=,state=,command="]
        listing, errors = super().capture(stage, query, timeout)
        valid(not errors.strip(), "controller_diagnostics")
        observed = set()
        output = []
        for line in listing.splitlines():
            pid, parent, group, cpu, state, cmd = line.split(None, 5)
            pid = int(pid)
            valid(pid in required and pid not in observed and float(cpu) == 0
                  and state[0] in "IS", "foreign_or_busy_controller")
            observed.add(pid)
            if pid == shell:
                valid(int(group) == shell and Path(cmd.split()[0]).name.lstrip("-") == "zsh", "shell_identity")
            else:
                if pid == first["parent"]:
                    valid(int(parent) == int(group) == shell, "controller_shell")
                output.append(f"{pid} {parent} {cpu} {cmd}")
        valid(not observed or observed == required, "partial_chain")
        self.record[stage + "_chain"] = sorted(observed)
        return "\n".join(output), errors


def original(spec):
    for path, pin in spec["source_sha256"].items():
        valid(digest(path) == pin, "source_" + Path(path).name)
    valid(shutil.which("colab-pool") == spec["colab_pool"]
          and digest(spec["colab_pool"]) == spec["status_sha256"], "status_pin")
    folder = prior.ROOT / "checks"
    registration = json.loads((folder / "protocol.json").read_bytes())
    result = json.loads((folder / "result.json").read_bytes())
    valid(result["protocol_sha256"] == digest(folder / "protocol.json") and result["eligible"] is None
          and result["stop"] == "tests_failed" and result["stage"] == "checks"
          and result["probe"]["exact"] and result["probe"]["sha256"] == spec["library_sha256"]
          and result["objects"]["link"] == spec["library_sha256"], "prior_attempt")
    tests = result["events"]["checks"][1][1]
    valid(tests["tests"] == tests["failures"] == 1 and tests["names"] == spec["test_names"][:14],
          "previous_tests")
    for field in ("micro", "seed", "parity_rows", "guard", "library", "disassemble", "isa_contract",
                  "machine", "torch_git", "packages", "timeout_s", "roles", "synthetic_only", "arm_source"):
        valid(registration[field] == spec[field], "changed_" + field)
    change = spec["dispatch_change"]
    pins = registration["source_sha256"].copy()
    valid(pins.pop(spec["arm_source"]) == change["before"] and spec["source_sha256"][spec["arm_source"]]
          == change["after"] and pins.items() <= spec["source_sha256"].items(), "source_delta")
    return result["objects"]


def run():
    valid(len(sys.argv) == 3 and sys.argv[1] == "checks" and sys.platform == "darwin"
          and sys.dont_write_bytecode and sys.flags.no_site and os.getpriority(os.PRIO_PROCESS, 0) == 19
          and os.environ.get("PYTHONPATH") == "scripts"
          and not any(os.environ.get(k) for k in ("DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH",
                                                  "DYLD_FRAMEWORK_PATH")), "launch")
    plan = ROOT / "protocol.json"
    valid(digest(plan) == sys.argv[2], "unregistered_protocol")
    spec = json.loads(plan.read_bytes())
    start, end = map(datetime.fromisoformat, spec["utc"])
    journal = Path(spec["journal_dir"])
    valid(spec["phase"] == "checks" and start <= now() < end and not journal.exists()
          and not (ROOT / "result.json").exists(), "fresh_slot")
    data = {"supervisor": os.getpid(), "start": now().isoformat(), "phase": spec["phase"],
            "protocol_sha256": sys.argv[2]}
    os.umask(0o077)
    write(ROOT / "attempt.json", data)
    data.update(guard={}, eligible=None, events={}, journals={}, reference_warning={}, stage="preflight",
                library=spec["library"], torch_git=spec["torch_git"], reused_build=True)
    try:
        watch = Watch(spec, end, data["guard"])
        watch.check()
        data["objects"] = original(spec)
        watch.preflight()
        journal.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                          HF_DEACTIVATE_ASYNC_LOAD="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
        prior.probe(watch, spec, data)
        events = prior.execute(watch, spec, data, "checks", journal)
        data["stage"] = "verify"
        decision = checks(events, spec)
        valid(list(data["events"]) == spec["roles"] and digest(spec["library"]) == data["objects"]["link"],
              "role_or_binary")
        watch.check()
        watch.spec = watch.spec | {key: [spec["guard"][key][1]] * 2
                                  for key in ("free_inactive_gib", "file_backed_gib")}
        watch.verify_remote("ps_final")
        watch.check()
        data.update(stage="verified", **decision)
    except BaseException as exc:
        data["stop"] = str(exc)[:180]
        data["error"] = type(exc).__name__
        raise
    finally:
        data["end"] = now().isoformat()
        write(ROOT / "result.json", data)
        print("D16b", data["end"], data["stage"], data["eligible"], data.get("stop"), flush=True)
        print("guard", {key: data["guard"].get(key) for key in (
            "max_pressure", "thermal_max", "stable_s", "min_free_inactive_gib", "min_file_backed_gib",
            "min_free_swap_mib", "initial_swapouts", "swapouts", "growth_mib", "combined_peak_bytes",
            "ps_verified", "ps_clients",
        )}, flush=True)


if __name__ == "__main__":
    run()
