from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from decode_kernels.__main__ import digest, now
from decode_kernels.analysis import valid
from decode_kernels.readmission import Pinned
from decode_qwen_pair_stats import ARMS, PROMPTS, analyze, order

ROOT = Path("experiments/decode/qwen_conv/d14")


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, separators=(",", ":"), sort_keys=True, allow_nan=False)
        stream.write("\n")


def verify(events, spec):
    def one(kind):
        matches = [row for name, row in events if name == kind]
        valid(len(matches) == 1, "record_" + kind)
        return matches[0]

    valid(events[0][0] == "startup" and events[-1][0] == "finished"
          and one("startup")["packages"] == spec["packages"], "runtime_version")
    for stage in ("startup", "finished"):
        valid(one(stage)["threads"] == one(stage)["interop"] == 1, "parallel_runtime")
    if spec["phase"] == "checks":
        row = one("checks")
        valid(len(events) == 3 and row["tests"] == len(set(row["names"])) == spec["unit_tests"]
              and row["errors"] == row["failures"] == row["skipped"] == 0, "synthetic_contract")
        return {"checks_passed": True}

    loaded = one("loaded")
    valid(loaded["missing"] == loaded["mismatches"] == 0 and min(loaded["reads"]) > 0
          and loaded["adapter_layers"] == 96 and loaded["layer_types"].count("linear_attention") == 18
          and all(loaded["parameters"][k]["bytes"] > 0 for k in ("base", "ordered")), "weight_coverage")
    valid(one("restored") == dict(identical_parameters=True, identical_prompts=True,
                                  stock=True, pread_removed=True), "restoration")
    valid(len(one("inputs")["prompt_lengths"]) == len(set(one("inputs")["prompt_sha256"])) == PROMPTS
          and 0 < one("warm")["tokens"] <= 4, "warm_or_inputs")
    audits = [x for k, x in events if k == "audit"]
    rows = [x for k, x in events if k == "row"]
    activity = [x for k, x in events if k == "activity"]
    expected = [["audit", i] for i in range(PROMPTS)]
    expected += [["measure", m, i, a] for m in (0, 1) for i, arms in order(m) for a in arms]
    valid(activity == expected and len(audits) == PROMPTS, "case_inventory")
    for i, audit in enumerate(audits):
        valid(i == audit["index"] and sorted(audit["hf_matches"]) == sorted(ARMS)
              and audit["calls_per_arm"] == 18 * (audit["steps"] - 1) and audit["compared_bytes"] > 0
              and len(audit["ids_sha256"]) == 64 and (not audit["limited"] or audit["steps"] == spec["limit"]),
              "parity_inventory")
    valid(all(row["ids_sha256"] == audits[row["index"]]["ids_sha256"] for row in rows),
          "greedy_replay")
    result = analyze(rows, [audit["steps"] for audit in audits])
    return {"analysis": result, "eligible": result["eligible"]}


def record(journal):
    events = []
    if journal.exists():
        for line in journal.read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n"):
                events.append(json.loads(line))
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
    journal = Path(spec["journal"])
    valid(spec["phase"] == sys.argv[1] and start <= now() < end and not journal.exists()
          and not (folder / "result.json").exists(), "fresh_slot")
    data = {"supervisor": os.getpid(), "start": now().isoformat(), "protocol_sha256": sys.argv[2]}
    write(folder / "attempt.json", data)
    data.update(eligible=None, guard={}, stage="preflight")
    try:
        watch = Pinned(spec, end, data["guard"])
        watch.check()
        for path, pin in spec["source_sha256"].items():
            valid(digest(path) == pin, "source_" + Path(path).name)
        valid(shutil.which("colab-pool") == spec["colab_pool"]
              and digest(spec["colab_pool"]) == spec["status_sha256"], "status_pin")
        if sys.argv[1] == "pilot":
            checks = ROOT / "checks"
            prior = json.loads((checks / "result.json").read_bytes())
            valid(prior["stage"] == "verified" and prior["checks_passed"] is True
                  and prior["protocol_sha256"] == digest(checks / "protocol.json"), "missing_checks")
            registration = json.loads((checks / "protocol.json").read_bytes())
            valid(registration["source_sha256"].items() <= spec["source_sha256"].items(), "post_check_edit")
            valid(all(spec[k] == v for k, v in registration["planned_pilot"].items()), "pilot_design")
        watch.preflight()
        data["stage"] = sys.argv[1]
        os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                          HF_DEACTIVATE_ASYNC_LOAD="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
        command = [sys.executable, "-B", "-I", "-u", spec["worker"], *sys.argv[1:], str(os.getpid())]
        _, log = watch.capture("pilot", command, spec["guard"]["worker_timeout_s"])
        data["stage"] = "verify"
        data["fallback_warning"] = "falling back to its reference PyTorch implementation" in log
        decision = verify(record(journal), spec)
        watch.check()
        watch.spec = watch.spec | {key: [spec["guard"][key][1]] * 2
                                  for key in ("free_inactive_gib", "file_backed_gib")}
        watch.verify_remote("ps_final")
        watch.check()
        data.update(stage="verified", **decision)
    except BaseException as exc:
        data["stop"] = str(exc)[:180]
        raise
    finally:
        data["end"] = now().isoformat()
        data["events"] = record(journal)
        if journal.exists():
            data["journal_sha256"] = digest(journal)
        write(folder / "result.json", data)
        print("D14", spec["phase"], data["end"], data["stage"], data["eligible"], data.get("stop"), flush=True)
        print("guard", {key: data["guard"].get(key) for key in (
            "max_pressure", "thermal_max", "stable_s", "min_free_inactive_gib", "min_file_backed_gib",
            "min_free_swap_mib", "initial_swapouts", "swapouts", "growth_mib", "combined_peak_bytes",
            "ps_verified", "ps_clients",
        )}, flush=True)


if __name__ == "__main__":
    run()
