from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from . import __main__ as pilot
from . import continuation
from .analysis import valid
from .host import Watch, controllers

ROOT = Path("experiments/decode/kernels/k1c")
PLAN = ROOT / "protocol.json"
BASE = continuation.ROOT
PRIOR = {
    "protocol": "eeddebd1e6ff2a8c5ec002c7674f1088a96cd46f42da270a1df4a93f9c65d976",
    "attempt": "8a389475e5032056976adc0edd30eed219294b2d0b4f59e2a32f750629b649e6",
    "result": "91a11405ef91d92982508cf260d8684b841a2744df42beb5edd3fa62b513121d",
}


def verify(spec):
    for name, digest in PRIOR.items():
        valid(pilot.digest(BASE / (name + ".json")) == digest, "prior_" + name)
    first = json.loads((BASE / "protocol.json").read_bytes())
    result = json.loads((BASE / "result.json").read_bytes())
    valid(result["protocol_sha256"] == PRIOR["protocol"] and result["stage"] == "preflight" and
          result["stop"] == "free_inactive_floor" and result["eligible"] is None and
          set(result["guard"]["processes"]) == {"status", "ps"} and "objects" not in result,
          "unexpected_K1b_outcome")
    for key, value in first.items():
        if key in {"id", "utc", "controllers", "command", "init_output", "aggregate"}:
            continue
        if key == "source_sha256":
            valid(value.items() <= spec[key].items(), "K1b_pins")
        else:
            valid(value == spec[key], "K1b_changed_" + key)
    for name, digest in spec["source_sha256"].items():
        valid(pilot.digest(name) == digest, "source_" + Path(name).name)
    valid(shutil.which("colab-pool") == spec["colab_pool"] and
          pilot.digest(spec["colab_pool"]) == spec["status_sha256"], "status_source")
    valid(not continuation.BUILD.exists(), "prior_build_present")


class Pinned(Watch):
    def verify_remote(self, stage):
        keys = ("parent", "child", "client")
        ids = [item[key] for item in self.identities for key in keys]
        valid(len(set(ids)) == len(ids) == 6, "controller_count")
        rows, _ = self.capture(stage, [
            "/bin/ps", "-ww", "-p", ",".join(map(str, ids)), "-o", "pid=,ppid=,pcpu=,command=",
        ], 3)
        clients = {item["client"]: item for item in self.identities}
        pairs, found = [], {}
        for line in rows.splitlines():
            pid, parent, cpu, command = line.split(None, 3)
            pid = int(pid)
            if pid not in clients:
                pairs.append(line)
                continue
            item = clients[pid]
            args = command.split()
            prefix = item["client_prefix"].split()
            valid(pid not in found and int(parent) == item["child"] and float(cpu) == 0,
                  "controller_client_pid_or_cpu")
            valid(args[:len(prefix)] == prefix and "-s" in args and
                  args[args.index("-s") + 1:args.index("-s") + 2] == [item["session"]],
                  "controller_client_command")
            found[pid] = command.strip()
        verified = controllers(self.identities, "\n".join(pairs))
        valid(all(clients[pid]["child"] in verified for pid in found), "controller_client_orphan")
        self.record[stage + "_verified"] = len(verified) // 2
        self.record[stage + "_clients"] = len(found)
        return verified | found

    def capture(self, stage, command, timeout):
        output, errors = super().capture(stage, command, timeout)
        if stage == "status":
            ids = {r[k] for r in self.identities for k in ("parent", "child", "client")}
            for item in json.loads(output)["host"]["active_compute_procs"]:
                text = item["command"]
                if "colab-pool run" in text or "/bin/colab " in text:
                    valid(item["pid"] in ids and item["cpu_pct"] == 0, "unbound_controller")
        return output, errors


class Continued(continuation.Continuation, Pinned):
    pass


def admit(spec, digest):
    start, end = map(datetime.fromisoformat, spec["admission"]["utc"])
    valid(start <= pilot.now() < end, "outside_admission")
    data = {"protocol_sha256": digest, "start": pilot.now().isoformat()}
    pilot.freeze("admission.attempt.json", data)
    data.update(passed=False, guard={})
    try:
        watch = Pinned(spec, end, data["guard"])
        watch.check()
        verify(spec)
        watch.preflight()
        watch.live = False
        watch.check()
        data["passed"] = True
    except BaseException as exc:
        data["stop"] = str(exc)[:200]
        raise
    finally:
        data["end"] = pilot.now().isoformat()
        pilot.freeze("admission.json", data)
        print("admission", data["passed"], data.get("stop"), data["end"], pilot.digest(ROOT / "admission.json"))
        print("guard", {key: data["guard"].get(key) for key in (
            "max_pressure", "thermal_max", "stable_s", "min_free_inactive_gib", "min_file_backed_gib",
            "min_free_swap_mib", "initial_swapouts", "swapouts", "growth_mib", "combined_peak_bytes",
            "ps_verified", "ps_clients",
        )}, flush=True)


def main():
    valid(sys.flags.no_site and sys.dont_write_bytecode and sys.platform == "darwin" and
          os.getpriority(os.PRIO_PROCESS, 0) == 19 and os.environ.get("PYTHONPATH") == "scripts" and
          not any(os.environ.get(k) for k in ("DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH")),
          "interpreter")
    valid(len(sys.argv) in (3, 4) and sys.argv[2] == pilot.digest(PLAN), "registration")
    mode, digest = sys.argv[1:3]
    spec = json.loads(PLAN.read_bytes())
    pilot.ROOT = ROOT
    pilot.PROTOCOL = PLAN
    if mode == "admit" and len(sys.argv) == 3:
        return admit(spec, digest)
    valid(mode == "run" and len(sys.argv) == 4, "explicit_run_only")
    start, end = map(datetime.fromisoformat, spec["utc"])
    valid(start <= pilot.now() < end, "outside_pilot")
    path = ROOT / "admission.json"
    valid(pilot.digest(path) == sys.argv[3], "admission_pin")
    admission = json.loads(path.read_bytes())
    valid(admission["passed"] is True and admission["protocol_sha256"] == digest and
          admission["guard"]["stable_s"] >= spec["guard"]["stable_s"] and
          set(admission["guard"]["processes"]) == {"status", "ps"}, "missing_admission")
    verify(spec)
    pilot.BUILD = continuation.BUILD
    pilot.Watch = Continued
    sys.argv[1:] = [digest]
    pilot.run()


if __name__ == "__main__":
    main()
