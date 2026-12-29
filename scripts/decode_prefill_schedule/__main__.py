from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from decode_kernels.__main__ import digest, now
from decode_kernels.analysis import valid
from decode_prefill import __main__ as original
from decode_prefill import verify as frozen
from decode_prefill_dispatch import __main__ as approved
from decode_prefill_dispatch.verify import checks as native_checks
from decode_prefill_validation import verify
from decode_qwen_pair_guard import record, write

ROOT = Path("experiments/decode/qwen_conv/d16d")


class Watch(approved.Watch):
    def verify_remote(self, stage):
        found = super().verify_remote(stage)
        valid(not found and not self.record[stage + "_chain"], "controllers_present")
        return found


def require_native(spec, data):
    for path, pin in spec["source_sha256"].items():
        valid(digest(path) == pin, "source_" + Path(path).name)
    valid(shutil.which("colab-pool") == spec["colab_pool"]
          and digest(spec["colab_pool"]) == spec["status_sha256"], "status_pin")
    for path, pin in spec["continuation"]["pins"].items():
        valid(digest(path) == pin, "schedule_" + Path(path).name)
    prior = Path("experiments/decode/qwen_conv/d16c/pilot")
    previous = json.loads((prior / "protocol.json").read_bytes())
    allowed = {"id", "command", "worker", "probe_worker", "journal_dir", "init_output", "aggregate", "utc"}
    valid(spec.keys() == previous.keys() | {"continuation"}
          and all(spec[key] == val for key, val in previous.items() if key not in allowed),
          "schedule_only")
    stop = json.loads((prior / "result.json").read_bytes())
    valid(stop["stage"] == "preflight" and stop["stop"] == "free_inactive_floor" and not stop["events"]
          and not stop["journals"] and stop["protocol_sha256"] == digest(prior / "protocol.json"),
          "prior_stop")
    plan = approved.ROOT / "protocol.json"
    result = approved.ROOT / "result.json"
    previous = json.loads(plan.read_bytes())
    valid(previous["source_sha256"].items() <= spec["source_sha256"].items()
          and previous["controllers"] == spec["controllers"], "d16b_pins")
    valid(str(result) == spec["checks_result"] and digest(result) == spec["checks_sha256"], "native_pin")
    receipt = json.loads(result.read_bytes())
    valid(receipt["stage"] == "verified" and receipt["eligible"] is True
          and receipt["protocol_sha256"] == digest(plan)
          and receipt["probe"]["sha256"] == receipt["objects"]["link"] == spec["library_sha256"]
          and receipt["probe"]["exact"] and receipt["dispatch_operator"] == spec["dispatch_operator"]
          and receipt["library"] == spec["library"] and receipt["torch_git"] == spec["torch_git"],
          "native_approval")
    events = receipt["events"]["checks"]
    frozen.runtime(events, previous)
    decision = native_checks(events, previous)
    valid(all(receipt[k] == v for k, v in decision.items()), "native_replay")
    data["native_checks_sha256"] = digest(result)
    if spec["phase"] == "pilot":
        data["objects"] = receipt["objects"]
        design = json.loads((original.ROOT / "checks/protocol.json").read_bytes())["planned_pilot"]
        changed = {"id", "command", "parent", "worker", "probe_worker", "journal_dir", "init_output",
                   "aggregate", "checks_result", "arithmetic"}
        valid(all(spec[k] == v for k, v in design.items() if k not in changed)
              and spec["arithmetic"] == previous["arithmetic"], "changed_pilot")
    else:
        valid(previous["guard"] == spec["guard"] and spec["synthetic_only"], "changed_tests")


def require_tests(spec, data, pin):
    folder = Path("experiments/decode/qwen_conv/d16c/checks")
    plan = folder / "protocol.json"
    result = folder / "result.json"
    valid(digest(plan) == spec["audit_registration_sha256"] and digest(result) == pin, "audit_pin")
    registration = json.loads(plan.read_bytes())
    receipt = json.loads(result.read_bytes())
    valid(registration["source_sha256"] == spec["source_sha256"] and receipt["stage"] == "verified"
          and receipt["protocol_sha256"] == digest(plan)
          and receipt["native_checks_sha256"] == spec["checks_sha256"]
          and receipt["verified_tests"] == registration["unit_tests"], "audit_checks_required")
    verify.tests(receipt["events"]["checks"], registration)
    data["audit_checks_sha256"] = pin


def run_tests(watch, spec, data, journal):
    data["stage"] = "checks"
    permit = journal / "checks.permit.json"
    write(permit, dict(role="checks", supervisor=os.getpid(), synthetic_only=True,
                       protocol_sha256=data["protocol_sha256"]))
    command = [sys.executable, "-B", "-I", "-u", spec["worker"], "checks", "checks",
               data["protocol_sha256"], digest(permit)]
    try:
        watch.capture("tests", command, spec["timeout_s"]["checks"])
    finally:
        path = journal / "checks.jsonl"
        data["events"]["checks"] = record(path)
        if path.exists():
            data["journals"]["checks"] = digest(path)
    return verify.tests(data["events"]["checks"], spec)


def pilot(watch, spec, data, journal):
    original.probe(watch, spec, data)
    events = original.execute(watch, spec, data, "audit", journal)
    audits = verify.audit(events, spec)
    data["cold"] = []
    for role in spec["cold"]:
        events = original.execute(watch, spec, data, role, journal)
        data["cold"].append(frozen.cold(events, spec, role))
    decision = verify.warm(original.execute(watch, spec, data, "warm", journal), spec, audits)
    valid(digest(spec["library"]) == data["objects"]["link"], "binary_changed")
    return decision


def run():
    valid((len(sys.argv) == 3 and sys.argv[1] == "checks" or len(sys.argv) == 4 and sys.argv[1] == "pilot")
          and sys.platform == "darwin" and sys.dont_write_bytecode and sys.flags.no_site
          and os.getpriority(os.PRIO_PROCESS, 0) == 19 and os.environ.get("PYTHONPATH") == "scripts"
          and not any(os.environ.get(k) for k in ("DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH",
                                                  "DYLD_FRAMEWORK_PATH")), "launch")
    folder = ROOT / sys.argv[1]
    plan = folder / "protocol.json"
    valid(digest(plan) == sys.argv[2], "unregistered_protocol")
    spec = json.loads(plan.read_bytes())
    start, end = map(datetime.fromisoformat, spec["utc"])
    journal = Path(spec["journal_dir"])
    valid(spec["phase"] == sys.argv[1] and start <= now() < end and not journal.exists()
          and not (folder / "result.json").exists(), "fresh_slot")
    data = {"supervisor": os.getpid(), "start": now().isoformat(), "phase": spec["phase"],
            "protocol_sha256": sys.argv[2]}
    os.umask(0o077)
    write(folder / "attempt.json", data)
    data.update(guard={}, eligible=None, events={}, journals={}, reference_warning={}, stage="preflight",
                library=spec["library"], torch_git=spec["torch_git"])
    try:
        watch = Watch(spec, end, data["guard"])
        watch.check()
        require_native(spec, data)
        if spec["phase"] == "pilot":
            require_tests(spec, data, sys.argv[3])
        watch.preflight()
        journal.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                          HF_DEACTIVATE_ASYNC_LOAD="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
        action = run_tests if spec["phase"] == "checks" else pilot
        decision = action(watch, spec, data, journal)
        data["stage"] = "verify"
        valid(list(data["events"]) == spec["roles"], "role_inventory")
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
        write(folder / "result.json", data)
        print("D16d", spec["phase"], data["end"], data["stage"], data["eligible"],
              data.get("verified_tests"), data.get("stop"), flush=True)
        print("guard", {key: data["guard"].get(key) for key in (
            "max_pressure", "thermal_max", "stable_s", "min_free_inactive_gib", "min_file_backed_gib",
            "min_free_swap_mib", "initial_swapouts", "swapouts", "growth_mib", "combined_peak_bytes",
            "ps_verified", "ps_clients",
        )}, flush=True)


if __name__ == "__main__":
    run()
