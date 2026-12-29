from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from decode_kernels.__main__ import digest, now
from decode_kernels.analysis import valid
from decode_prefill import __main__ as original
from decode_prefill import verify as frozen
from decode_prefill_schedule import __main__ as previous
from decode_prefill_validation import verify
from decode_qwen_pair_guard import write

ROOT = Path("experiments/decode/qwen_conv/d16e/pilot")
PRIOR = previous.ROOT / "pilot"
REPLAY = ["audit", "cold0", "cold1", "cold2"]
REMAINING = ["cold3", "warm"]


def require_registration(spec, data, pin):
    completion = spec["secondary"]
    for path, expected in completion["pins"].items():
        valid(digest(path) == expected, "completion_" + Path(path).name)
    prior = json.loads((PRIOR / "protocol.json").read_bytes())
    changed = {"id", "command", "parent", "worker", "probe_worker", "journal_dir", "init_output",
               "aggregate", "utc", "roles", "cold"}
    valid(spec.keys() == prior.keys() | {"secondary"}
          and all(spec[k] == v for k, v in prior.items() if k not in changed)
          and prior["roles"] == REPLAY + REMAINING and spec["roles"] == REMAINING
          and spec["cold"] == {"cold3": prior["cold"]["cold3"]}
          and completion["replay"] == REPLAY and not completion["promotion"]
          and not completion["cross_window_cold_effect"], "changed_design")
    for key in ("worker", "probe_worker"):
        source = Path(prior[key]).read_bytes()
        valid(Path(spec[key]).read_bytes() == source.replace(b"qwen_conv/d16d", b"qwen_conv/d16e"),
              "changed_" + key)
    previous.require_native(prior, data)
    previous.require_tests(prior, data, pin)
    return prior


def replay(prior, spec, data):
    data["stage"] = "replay"
    attempt = json.loads((PRIOR / "attempt.json").read_bytes())
    path = PRIOR / "result.json"
    receipt = json.loads(path.read_bytes())
    valid(digest(path) == spec["secondary"]["pins"][str(path)]
          and all(receipt[k] == v for k, v in attempt.items())
          and receipt["protocol_sha256"] == digest(PRIOR / "protocol.json")
          and receipt["stage"] == "cold3" and receipt["stop"] == "free_inactive_floor"
          and receipt["error"] == "SystemExit" and receipt["eligible"] is None, "prior_stop")
    valid(all(receipt[k] == data[k] for k in ("phase", "objects", "probe", "library", "torch_git",
                                            "audit_checks_sha256", "native_checks_sha256"))
          and receipt["isa"]["fmopa"] == data["isa"]["fmopa"] >= 4, "prior_provenance")
    processes = receipt["guard"]["processes"]
    events = receipt["events"]
    valid(set(events) == set(REPLAY + ["cold3"]) and not events["cold3"]
          and set(processes["cold3"]) == {"monitor"} and "warm" not in processes
          and set(receipt["journals"]) == set(REPLAY)
          and all(processes[role]["exit"] == 0 for role in REPLAY), "prior_inventory")
    for role in REPLAY:
        frozen.runtime(events[role], prior)
    audits = verify.audit(events["audit"], prior)
    valid(receipt["cold"] == [frozen.cold(events[name], prior, name) for name in REPLAY[1:]],
          "prior_cold_receipts")
    data["replay"] = dict(result_sha256=digest(path), protocol_sha256=receipt["protocol_sha256"],
                          journals=receipt["journals"], roles=REPLAY, audited_inputs=len(audits),
                          prior_stop=receipt["stop"], prior_end=receipt["end"])
    return audits


def complete(watch, prior, spec, data, journal):
    original.probe(watch, spec, data)
    audits = replay(prior, spec, data)
    events = original.execute(watch, spec, data, "cold3", journal)
    data["cold3_descriptive"] = frozen.cold(events, spec, "cold3")
    events = original.execute(watch, spec, data, "warm", journal)
    decision = verify.warm(events, spec, audits)
    valid(digest(spec["library"]) == data["objects"]["link"], "binary_changed")
    return decision


def run():
    valid(len(sys.argv) == 4 and sys.argv[1] == "pilot" and sys.platform == "darwin"
          and sys.dont_write_bytecode and sys.flags.no_site and os.getpriority(os.PRIO_PROCESS, 0) == 19
          and os.environ.get("PYTHONPATH") == "scripts"
          and not any(os.environ.get(k) for k in ("DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH",
                                                  "DYLD_FRAMEWORK_PATH")), "launch")
    plan = ROOT / "protocol.json"
    valid(digest(plan) == sys.argv[2], "unregistered_protocol")
    spec = json.loads(plan.read_bytes())
    start, end = map(datetime.fromisoformat, spec["utc"])
    journal = Path(spec["journal_dir"])
    valid(spec["phase"] == sys.argv[1] and start <= now() < end and not journal.exists()
          and not (ROOT / "result.json").exists(), "fresh_slot")
    data = {"supervisor": os.getpid(), "start": now().isoformat(), "phase": spec["phase"],
            "protocol_sha256": sys.argv[2], "secondary_only": True, "promotion": False,
            "cross_window_cold_effect": False}
    os.umask(0o077)
    write(ROOT / "attempt.json", data)
    data.update(guard={}, eligible=None, secondary_warm_passed=None, events={}, journals={},
                reference_warning={}, stage="preflight", library=spec["library"], torch_git=spec["torch_git"])
    try:
        watch = previous.Watch(spec, end, data["guard"])
        watch.check()
        prior = require_registration(spec, data, sys.argv[3])
        watch.preflight()
        journal.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                          HF_DEACTIVATE_ASYNC_LOAD="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
        decision = complete(watch, prior, spec, data, journal)
        data["stage"] = "verify"
        valid(list(data["events"]) == REMAINING, "role_inventory")
        watch.check()
        watch.spec = watch.spec | {key: [spec["guard"][key][1]] * 2
                                  for key in ("free_inactive_gib", "file_backed_gib")}
        watch.verify_remote("ps_final")
        watch.check()
        data.update(stage="verified", secondary_warm_passed=decision["eligible"], sweeps=decision["sweeps"])
    except BaseException as exc:
        data["stop"] = str(exc)[:180]
        data["error"] = type(exc).__name__
        raise
    finally:
        data["end"] = now().isoformat()
        write(ROOT / "result.json", data)
        print("D16e secondary", data["end"], data["stage"], data["secondary_warm_passed"],
              data.get("stop"), flush=True)
        print("guard", {key: data["guard"].get(key) for key in (
            "max_pressure", "thermal_max", "stable_s", "min_free_inactive_gib", "min_file_backed_gib",
            "min_free_swap_mib", "initial_swapouts", "swapouts", "growth_mib", "combined_peak_bytes",
            "ps_verified", "ps_clients",
        )}, flush=True)


if __name__ == "__main__":
    run()
