from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

from decode_confirm import verify
from decode_confirm.design import BASE, ROOT, STAGES, admit
from decode_confirm.host import Watch
from decode_confirm.registration import read_pin, resolve
from decode_kernels.__main__ import digest, now
from decode_kernels.analysis import valid
from decode_prefill import __main__ as original
from decode_prefill_completion import __main__ as precedent
from decode_qwen_pair_guard import record, write


def provenance(spec, data):
    for path, pin in spec["source_sha256"].items():
        valid(digest(path) == pin, "source_" + Path(path).name)
    prior_spec = json.loads((BASE / "protocol.json").read_bytes())
    source = BASE / "result.json"
    result = read_pin(source, spec["source_sha256"][str(source)])
    valid(result["protocol_sha256"] == digest(BASE / "protocol.json")
          and result["stage"] == "verified" and result["secondary_warm_passed"] is True
          and result["eligible"] is None and not result["promotion"], "prior_history")
    precedent.require_registration(prior_spec, data, result["audit_checks_sha256"])
    valid(result["probe"]["exact"] and result["probe"]["sha256"] == data["objects"]["link"]
          == spec["library_sha256"], "inherited_binary")


def receipt(spec, phase, pin, predecessor, evidence):
    folder = ROOT / phase
    replay = read_pin(folder / "result.json", pin)
    prior = read_pin(folder / "protocol.json", replay["protocol_sha256"])
    valid(prior["phase"] == phase and prior["registration_sha256"] == spec["registration_sha256"]
          and replay["phase"] == phase and replay["stage"] == "verified"
          and replay["prior_sha256"] == predecessor and replay["decision"]["passed"] is True
          and replay["probe"]["sha256"] == spec["library_sha256"] and replay["probe"]["exact"]
          and replay["promotion"] is False and "stop" not in replay, "incomplete_" + phase)
    attempt = json.loads((folder / "attempt.json").read_bytes())
    valid(all(replay[k] == v for k, v in attempt.items()) and set(replay["journals"]) == set(prior["roles"]),
          "receipt_" + phase)
    result = verify.stage(replay["events"], resolve(prior), evidence)
    valid(replay["decision"] == result, "replay_" + phase)
    return result


def prerequisites(spec, data):
    pin = spec["source_sha256"][str(BASE / "result.json")]
    evidence = None
    for stage in STAGES[:STAGES.index(spec["phase"])]:
        successor = digest(ROOT / stage / "result.json")
        report = receipt(spec, stage, successor, pin, evidence)
        if stage == "audit":
            evidence = report
        pin = successor
    valid(pin == data["prior_sha256"], "prerequisite_receipt")
    return evidence


def execute(watch, spec, data, role, journal, evidence):
    data["stage"] = role
    pinned = data["objects"]["link"]
    valid(digest(spec["library"]) == pinned and data["probe"]["sha256"] == pinned, "binary_changed")
    permit = journal / (role + ".permit.json")
    ticket = dict(role=role, supervisor=os.getpid(), protocol_sha256=data["protocol_sha256"],
                  library_sha256=pinned, probe_exact=data["probe"]["exact"], isa_verified=data["isa"]["fmopa"] >= 4,
                  launch_ns=perf_counter_ns())
    if evidence:
        ticket.update(manifest=evidence["manifest"], references=evidence["references"])
    write(permit, ticket)
    command = [sys.executable, "-B", "-I", "-u", spec["worker"], spec["phase"], role,
               data["protocol_sha256"], digest(permit)]
    try:
        _, errors = watch.capture("tests" if role == "checks" else role, command, spec["timeout_s"][role])
        data["reference_warning"][role] = "falling back to its reference PyTorch implementation" in errors
    finally:
        path = journal / (role + ".jsonl")
        data["events"][role] = record(path)
        if path.exists():
            data["journals"][role] = digest(path)
    events = data["events"][role]
    verify.process(events, spec, evidence, role)
    print("verified runtime", role, flush=True)


def run():
    valid(len(sys.argv) == 4 and sys.argv[1] in STAGES and sys.platform == "darwin"
          and sys.dont_write_bytecode and sys.flags.no_site and os.getpriority(os.PRIO_PROCESS, 0) == 19
          and os.environ.get("PYTHONPATH") == "scripts"
          and not any(os.environ.get(k) for k in ("DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH",
                                                  "DYLD_FRAMEWORK_PATH")), "launch")
    phase, plan_pin, previous_pin = sys.argv[1:]
    folder = ROOT / phase
    plan = read_pin(folder / "protocol.json", plan_pin)
    spec = resolve(plan)
    valid(spec["phase"] == phase, "phase")
    admit(phase, spec["schedule"], now().timestamp())
    end = datetime.fromisoformat(spec["utc"][1])
    journal = Path(spec["journal_dir"])
    valid(not journal.exists() and not (folder / "result.json").exists(), "fresh_slot")
    data = dict(supervisor=os.getpid(), start=now().isoformat(), phase=phase, protocol_sha256=plan_pin,
                registration_sha256=spec["registration_sha256"], prior_sha256=previous_pin,
                promotion=False, production_edits=False, borrowed_calls=0)
    os.umask(0o077)
    write(folder / "attempt.json", data)
    data.update(guard={}, eligible=None, events={}, journals={}, reference_warning={}, stage="preflight",
                library=spec["library"], torch_git=spec["torch_git"])
    try:
        watch = Watch(spec, end, data["guard"])
        watch.check()
        provenance(spec, data)
        evidence = prerequisites(spec, data)
        watch.preflight()
        journal.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                          HF_DEACTIVATE_ASYNC_LOAD="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
        original.probe(watch, spec, data)
        for role in spec["roles"]:
            execute(watch, spec, data, role, journal, evidence)
        data["stage"] = "verify"
        decision = verify.stage(data["events"], spec, evidence)
        valid(digest(spec["library"]) == data["objects"]["link"], "binary_changed")
        watch.check()
        watch.spec = watch.spec | {key: [spec["guard"][key][1]] * 2
                                  for key in ("free_inactive_gib", "file_backed_gib")}
        watch.verify_remote("ps_final")
        watch.check()
        data.update(stage="verified", decision=decision)
        if phase == "cold":
            data["eligible"] = decision["passed"]
    except BaseException as exc:
        data["stop"] = str(exc)[:180]
        data["error"] = type(exc).__name__
        raise
    finally:
        data["end"] = now().isoformat()
        write(folder / "result.json", data)
        print("D17", phase, data["end"], data["stage"], data.get("decision", {}).get("passed"),
              data.get("stop"), flush=True)
        print("guard", {key: data["guard"].get(key) for key in (
            "max_pressure", "thermal_max", "stable_s", "min_free_inactive_gib", "min_file_backed_gib",
            "min_free_swap_mib", "initial_swapouts", "swapouts", "growth_mib", "combined_peak_bytes",
            "ps_verified", "ps_clients",
        )}, flush=True)


if __name__ == "__main__":
    run()
