from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

FIELDS = {
    "logs", "arm", "block", "cpu_s", "worker_sha256", "primary", "endpoints", "abandoned",
    "clock_ns", "updates", "stopping", "events",
}


def read(path, expected, check):
    check()
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 16 * 2**20:
        raise ValueError("unexpected_clock_receipt")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("changed_clock_receipt")
    return json.loads(data, object_hook=lambda row: {k: v for k, v in row.items() if k in FIELDS})


def p95(values):
    data = sorted(values)
    index = (len(data) - 1) * 0.95
    low = int(index)
    return round((data[low] + (index - low) * (data[math.ceil(index)] - data[low])) / 1e6, 6)


def costs(rows, native):
    observed, free_repeats = [], []
    counts = Counter()
    removable_cpu = 0
    for row in rows:
        for key in ("endpoints", "abandoned"):
            for capture in row[key]:
                seen = False
                credit = 0
                for update in capture["updates"]:
                    counts["stop" if update["stopping"] else "partial"] += 1
                    for stage, begin, end, start_cpu, end_cpu, error in update["events"]:
                        if stage != 1:
                            continue
                        if error or begin >= end or start_cpu > end_cpu:
                            raise ValueError("invalid_encoder_clock")
                        counts["encoder"] += 1
                        if seen:
                            counts["repeat"] += 1
                            credit += end - begin
                            removable_cpu += end_cpu - start_cpu
                        seen = True
                if key == "endpoints":
                    origin, due, began, entry, returned, drained = capture["clock_ns"]
                    if not origin < due <= began <= entry <= returned <= drained:
                        raise ValueError("clock_order")
                    observed.append(returned - due)
                    free_repeats.append(max(0, returned - due - credit))
    if (
        len(rows) != 36 or len(observed) != 46 or counts["stop"] != 46 or counts["partial"] != 110
        or counts["encoder"] != (153 if native else 0)
    ):
        raise ValueError("changed_clock_counts")
    return {
        "observed_p95_ms": p95(observed), "ideal_p95_ms": p95(free_repeats),
        "counts": dict(counts), "free_repeat_cpu_s": removable_cpu / 1e9,
    }


def screen(spec, result, check):
    for name, phase, sha in spec["clocks"]:
        summary = Path("experiments/decode/live_asr/gamma") / name / (phase + ".json")
        work = Path("out/decode/live_asr/gamma") / name / "work" / phase
        logs = {r["arm"]: r for r in read(summary, sha, check)["logs"]}
        trial = {}
        for arm in ("zero", "wheel"):
            log = logs[arm]
            worker = work / f"{log['block']}_{arm}.json"
            rows = read(worker, log["worker_sha256"], check)["primary"]
            trial[arm] = costs(rows, arm == "zero") | {
                "process_cpu_s": log["cpu_s"], "worker_sha256": log["worker_sha256"],
            }
        zero = trial["zero"]
        best_p95 = min(v["observed_p95_ms"] for v in trial.values())
        best_cpu = min(v["process_cpu_s"] for v in trial.values())
        trial["p95_headroom_ms"] = best_p95 - zero["ideal_p95_ms"]
        trial["cpu_headroom_fraction"] = 1 - (zero["process_cpu_s"] - zero["free_repeat_cpu_s"]) / best_cpu
        result[phase] = trial
        if trial["cpu_headroom_fraction"] < spec["cpu_fraction"] or trial["p95_headroom_ms"] < spec["p95_ms"]:
            return "insufficient_optimistic_headroom"
    return None
