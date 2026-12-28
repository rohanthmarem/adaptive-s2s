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
from decode_qwen_pair_guard import record, verify as paired_verify, write
from decode_qwen_pair_stats import PROMPTS, analyze, order

ROOT = Path("experiments/decode/qwen_conv/d15")


def select(shapes):
    valid(len(shapes) == 50 and len({s for _, s in shapes}) >= 2, "validation_prefix_diversity")
    prompt = sorted(range(50), key=lambda i: (*shapes[i], i))
    speech = sorted(range(50), key=lambda i: (*shapes[i][::-1], i))
    pool = [speech[0], speech[-1], prompt[0], prompt[-1]]
    pool.extend(speech[r] for r in (7, 42, 14, 35, 21, 28))
    selected = list(dict.fromkeys(pool))[:8]
    valid(len(selected) == 8, "selection_count")
    return sorted(selected, key=lambda i: (*shapes[i], i))


def breakpoints(count):
    return {0, count // 2, count - 1}


def verify(events, spec):
    if spec["phase"] == "checks":
        return paired_verify(events, spec)

    def one(kind):
        rows = [x for name, x in events if name == kind]
        valid(len(rows) == 1, "missing_" + kind)
        return rows[0]

    valid(events[0][0] == "startup" and events[-1][0] == "finished"
          and one("startup")["packages"] == spec["packages"], "runtime")
    for stage in ("startup", "finished"):
        valid(one(stage)["threads"] == one(stage)["interop"] == 1, "parallel_runtime")
    inputs = one("inputs")
    shapes = inputs["shapes"]
    valid(inputs["selected"] == select(shapes) and len(inputs["sha256"]) == PROMPTS,
          "validation_selection")
    loaded = one("loaded")
    valid(loaded["missing"] == loaded["mismatches"] == loaded["unexpected"] == 0
          and min(loaded["reads"]) > 0 and loaded["adapter_layers"] == 96
          and loaded["parameters"]["bridge"] and loaded["layer_types"].count("linear_attention") == 18,
          "weight_coverage")
    valid(one("restored") == dict(parameters=True, inputs=True, stock=True, pread_removed=True, hooks=True, mode=True)
          and 0 < one("warm")["tokens"] <= 4, "restoration_or_warmup")
    audits = [x for k, x in events if k == "audit"]
    rows = [x for k, x in events if k == "row"]
    activity = [x for k, x in events if k == "activity"]
    expected = [["audit", i] for i in range(PROMPTS)]
    expected += [["measure", m, i, a] for m in (0, 1) for i, arms in order(m) for a in arms]
    valid(activity == expected and len(audits) == PROMPTS, "case_inventory")
    for i, audit in enumerate(audits):
        steps = audit["steps"]
        length, slots = shapes[inputs["selected"][i]]
        valid(audit["index"] == i and audit["checkpoints"] == sorted(breakpoints(steps))
              and audit["positions_per_axis"] == steps and audit["audited_updates"] == 18 * (steps - 1)
              and audit["position_bytes"] == (length + steps - 1) * 4 * 8
              and audit["embedding_bytes"] == (length + steps - 1) * 1024 * 2
              and audit["prefix_bytes"] == slots * 1024 * 4 and audit["logit_cache_bytes"] > 0
              and len(audit["ids_sha256"]) == len(audit["prefix_sha256"]) == 64
              and (not audit["limited"] or steps == spec["limit"]), "parity_inventory")
    for row in rows:
        audit = audits[row["index"]]
        valid(row["ids_sha256"] == audit["ids_sha256"] and row["updates"] ==
              (audit["audited_updates"] if row["arm"] == "dot" else 0), "greedy_or_dispatch")
    result = analyze(rows, [a["steps"] for a in audits])
    return {"sweeps": result["sweeps"], "eligible": result["eligible"]}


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
        print("D15", spec["phase"], data["end"], data["stage"], data["eligible"], data.get("stop"), flush=True)
        print("guard", {key: data["guard"].get(key) for key in (
            "max_pressure", "thermal_max", "stable_s", "min_free_inactive_gib", "min_file_backed_gib",
            "min_free_swap_mib", "initial_swapouts", "swapouts", "growth_mib", "combined_peak_bytes",
            "ps_verified", "ps_clients",
        )}, flush=True)


if __name__ == "__main__":
    run()
