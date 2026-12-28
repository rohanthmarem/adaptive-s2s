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

ROOT = Path("experiments/decode/qwen_conv/d13b")
PLAN = ROOT / "protocol.json"


def freeze(name, value):
    with (ROOT / name).open("x") as writer:
        json.dump(value, writer, separators=(",", ":"), sort_keys=True, allow_nan=False)
        writer.write("\n")


def verify(data, spec):
    validation = data["validation"]
    valid(validation["unit_tests"] == spec["unit_tests"], "unit_checks")
    valid(set(validation["checks"]) == {"7", str(spec["channels"])}, "geometry")
    exact = set(spec["arms"])
    for check in validation["checks"].values():
        events = check["dispatch"]["events"]
        valid(check["dispatch"]["red"] and events["stock"]["columns"] == 2
              and events["dot"]["columns"] == events["crop"]["columns"] == 1, "dispatch")
        valid(set(check["cases"]) == set(spec["validation_cases"]), "case_inventory")
        for row in check["cases"].values():
            valid(row["steps"] == 16, "repeated_updates")
            for key in ("output_bit_mismatches", "state_failures"):
                valid(set(row[key]) == set(spec["arms"]), "control_missing")
                for arm, count in row[key].items():
                    valid(type(count) is int and count >= 0, "invalid_count")
                    if count:
                        exact.discard(arm)
    valid("stock" in exact and validation["exact"] == [s for s in spec["arms"] if s in exact],
          "parity_classification")
    measurement = data["measurement"]
    valid(len(measurement["sweeps"]) == 2, "missing_mirror")
    eligible = {name: name in exact for name in ("dot", "crop")}
    for index, sweep in enumerate(measurement["sweeps"]):
        totals = sweep["updates_ns"]
        valid(index == sweep["mirror"] and set(totals) == exact, "arm_inventory")
        for arm, fields in totals.items():
            for clock in ("wall", "cpu", "thread"):
                times = fields[clock]
                valid(times["n"] == 384 and times["total"] > 0
                      and times["mean"] == times["total"] / 384
                      and 0 <= times["p50"] <= times["p95"] <= times["max"], "clock")
            if arm != "stock":
                delta = totals["stock"]["cpu"]["total"] - fields["cpu"]["total"]
                valid(sweep["saved"][arm]["cpu_mean_ns"] == delta / 384, "attribution")
                eligible[arm] &= delta >= spec["break_even_ns"] * 384
    valid(eligible == measurement["eligible"], "decision")
    return eligible


def run():
    valid(len(sys.argv) == 2 and sys.argv[1] == digest(PLAN) and sys.platform == "darwin"
          and sys.dont_write_bytecode and sys.flags.no_site and os.getpriority(os.PRIO_PROCESS, 0) == 19
          and os.environ.get("PYTHONPATH") == "scripts"
          and not any(os.environ.get(k) for k in ("DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH",
                                                  "DYLD_FRAMEWORK_PATH")), "launch")
    spec = json.loads(PLAN.read_bytes())
    start, end = map(datetime.fromisoformat, spec["utc"])
    valid(start <= now() < end and not (ROOT / "result.json").exists(), "outside_fresh_slot")
    data = {"supervisor": os.getpid(), "start": now().isoformat(), "protocol_sha256": sys.argv[1]}
    freeze("attempt.json", data)
    data.update(eligible=None, guard={}, stage="preflight")
    try:
        watch = Pinned(spec, end, data["guard"])
        watch.check()
        for path, pin in spec["source_sha256"].items():
            valid(digest(path) == pin, "source_" + Path(path).name)
        valid(shutil.which("colab-pool") == spec["colab_pool"]
              and digest(spec["colab_pool"]) == spec["status_sha256"], "status_pin")
        watch.preflight()
        data["stage"] = "synthetic"
        os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
        command = [sys.executable, "-B", "-I", "-u", spec["worker"], sys.argv[1], str(os.getpid())]
        result, log = watch.capture("pilot", command, 265)
        data["stage"] = "verify"
        data["progress"] = []
        data["fallback_warning"] = "falling back to its reference PyTorch implementation" in log
        for line in result.splitlines():
            if line == "importing":
                continue
            prefix, payload = line.split(" ", 1)
            if prefix == "activity":
                data["progress"].append([int(s) for s in payload.split()])
            else:
                valid(prefix in {"startup", "validation", "measurement"} and prefix not in data, "worker_record")
                data[prefix] = json.loads(payload)
        valid(data["progress"] == [[m, b if m == 0 else 47 - b, 8 * (b + 1)]
                                  for m in (0, 1) for b in range(7, 48, 8)], "block_progress")
        valid(data["startup"]["threads"] == data["startup"]["interop"] == 1, "thread_count")
        decision = verify(data, spec)
        watch.check()
        watch.spec = watch.spec | {"free_inactive_gib": [spec["guard"]["free_inactive_gib"][1]] * 2,
                                   "file_backed_gib": [spec["guard"]["file_backed_gib"][1]] * 2}
        watch.verify_remote("ps_final")
        watch.check()
        data.update(stage="verified", eligible=decision)
    except BaseException as exc:
        data["stop"] = str(exc)[:180]
        raise
    finally:
        data["end"] = now().isoformat()
        freeze("result.json", data)
        print("D13", data["end"], data["stage"], data["eligible"], data.get("stop"), flush=True)
        print("guard", {key: data["guard"].get(key) for key in (
            "max_pressure", "thermal_max", "stable_s", "min_free_inactive_gib", "min_file_backed_gib",
            "min_free_swap_mib", "initial_swapouts", "swapouts", "growth_mib", "combined_peak_bytes",
            "ps_verified", "ps_clients",
        )}, flush=True)


if __name__ == "__main__":
    run()
