from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

from decode_kernels.__main__ import digest, now
from decode_kernels.analysis import valid
from decode_kernels.readmission import Pinned
from decode_prefill import isa, verify
from decode_qwen_pair_guard import record, write

ROOT = Path("experiments/decode/qwen_conv/d16")
BUILD = Path("out/decode/qwen_conv/d16/native")


class Watch(Pinned):
    def check(self):
        stamp = super().check()
        if "preflight" not in self.record and self.low != self.record["initial_swap_used_mib"]:
            raise SystemExit("unstable_swap")
        return stamp

    def measure(self, proc, stage):
        super().measure(proc, "ps" if stage == "disassembly" else stage)


def compile_library(watch, spec, data):
    BUILD.mkdir(mode=0o700, exist_ok=False, parents=True)
    os.environ["TMPDIR"] = str(BUILD.resolve())
    for stage in ("sme", "compile", "link"):
        command = spec["build"][stage]
        path = Path(command[-1])
        data["stage"] = stage
        valid(path.parent == BUILD and not path.exists(), "build_path")
        _, errors = watch.capture(stage, command, 45)
        if errors.strip():
            data["diagnostic"] = errors.strip()[:500]
            raise SystemExit(stage + "_warning")
        valid(path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid(), "unowned_artifact")
        data["objects"][stage] = digest(path)


def require_checks(spec, data):
    folder = ROOT / "checks"
    registration = json.loads((folder / "protocol.json").read_bytes())
    valid(registration["source_sha256"].items() <= spec["source_sha256"].items()
          and all(spec[k] == v for k, v in registration["planned_pilot"].items()), "changed_design")
    result = folder / "result.json"
    valid(str(result) == spec["checks_result"] and digest(result) == spec["checks_sha256"], "receipt_pin")
    checks = json.loads(result.read_bytes())
    valid(checks["stage"] == "verified" and checks["eligible"] is True
          and checks["protocol_sha256"] == digest(folder / "protocol.json")
          and checks["probe"]["sha256"] == checks["objects"]["link"] and checks["probe"]["exact"],
          "checks_required")
    data["objects"] = checks["objects"]


def probe(watch, spec, data):
    library = Path(spec["library"])
    pin = data["objects"]["link"]
    valid(library.parent == BUILD and not library.is_symlink() and library.is_file()
          and digest(library) == pin, "library_changed")
    data["stage"] = "disassembly"
    listing, errors = watch.capture("disassembly", spec["disassemble"], 6)
    if errors.strip():
        data["diagnostic"] = errors.strip()[:500]
    valid(not errors.strip(), "disassembly_diagnostics")
    data["isa"] = isa.audit(listing, library.read_bytes())
    valid(digest(library) == pin, "changed_during_audit")
    data["stage"] = "probe"
    command = [sys.executable, "-B", "-I", "-S", "-u", spec["probe_worker"],
               spec["phase"], data["protocol_sha256"], pin, str(os.getpid())]
    text, errors = watch.capture("probe", command, 12)
    valid(not errors.strip(), "probe_diagnostics")
    proof = json.loads(text)
    valid(proof == dict(width=64, exact=True, cells=8704, sha256=pin), "sme_probe")
    data["probe"] = proof
    print("ISA", data["isa"]["fmopa"], "probe", proof["cells"], "exact", flush=True)


def execute(watch, spec, data, role, journal):
    data["stage"] = role
    pinned = data["objects"]["link"]
    valid(digest(spec["library"]) == pinned and data["probe"]["sha256"] == pinned, "binary_changed")
    permit = journal / (role + ".permit.json")
    ticket = dict(role=role, supervisor=os.getpid(), protocol_sha256=data["protocol_sha256"],
                  library_sha256=pinned, probe_exact=data["probe"]["exact"], isa_verified=data["isa"]["fmopa"] >= 4,
                  launch_ns=perf_counter_ns())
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
    verify.runtime(events, spec)
    print("verified runtime", role, flush=True)
    return events


def run():
    valid(len(sys.argv) == 3 and sys.argv[1] in ("checks", "pilot") and sys.platform == "darwin"
          and sys.dont_write_bytecode and sys.flags.no_site and os.getpriority(os.PRIO_PROCESS, 0) == 19
          and os.environ.get("PYTHONPATH") == "scripts"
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
    data.update(guard={}, eligible=None, events={}, objects={}, journals={}, reference_warning={},
                stage="preflight", library=spec["library"], torch_git=spec["torch_git"])
    try:
        watch = Watch(spec, end, data["guard"])
        watch.check()
        for path, pin in spec["source_sha256"].items():
            valid(digest(path) == pin, "source_" + Path(path).name)
        valid(shutil.which("colab-pool") == spec["colab_pool"]
              and digest(spec["colab_pool"]) == spec["status_sha256"], "status_pin")
        if spec["phase"] == "pilot":
            require_checks(spec, data)
        watch.preflight()
        journal.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                          HF_DEACTIVATE_ASYNC_LOAD="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
        if spec["phase"] == "checks":
            compile_library(watch, spec, data)
        probe(watch, spec, data)
        if spec["phase"] == "checks":
            events = execute(watch, spec, data, "checks", journal)
            decision = verify.checks(events, spec)
        else:
            events = execute(watch, spec, data, "audit", journal)
            audits = verify.audit(events, spec)
            data["cold"] = []
            for role in spec["cold"]:
                events = execute(watch, spec, data, role, journal)
                data["cold"].append(verify.cold(events, spec, role))
            decision = verify.warm(execute(watch, spec, data, "warm", journal), audits)
        data["stage"] = "verify"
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
        write(folder / "result.json", data)
        print("D16", spec["phase"], data["end"], data["stage"], data["eligible"], data.get("stop"), flush=True)
        print("guard", {key: data["guard"].get(key) for key in (
            "max_pressure", "thermal_max", "stable_s", "min_free_inactive_gib", "min_file_backed_gib",
            "min_free_swap_mib", "initial_swapouts", "swapouts", "growth_mib", "combined_peak_bytes",
            "ps_verified", "ps_clients",
        )}, flush=True)


if __name__ == "__main__":
    run()
