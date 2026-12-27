from __future__ import annotations

import argparse
import re
from collections import defaultdict

import decode_note_process_study as trial
import decode_note_report as original
from decode_note_study import LIMIT, SPEC, digest, read, write_json

LOCK = "e555ddc609a088d2c68c8c22503b48d931db00173b5177d5deb371a5233f592b"
RESULT = SPEC.with_name("process_results.json")
MIB = 2**20
IDENTITY = ("files", "mel", "word_count", "transcript")


def validate_stages(stages, names, limit):
    previous = (0, 0)
    for name in names:
        elapsed, peak = stages[name]
        if not (previous[0] <= elapsed <= limit and previous[1] <= peak < LIMIT * MIB and peak > 0):
            raise ValueError("Invalid stage")
        previous = (elapsed, peak)


def metrics(row, spec, index):
    duration, arm = spec["order"][index]
    guard = row["guard"]
    if (row["index"], guard["index"], row["arm"], row["duration"], row["registration"]) != (
        index,
        index,
        arm,
        duration,
        LOCK,
    ):
        raise ValueError("Out of order")
    if (
        guard["returncode"] != 0
        or guard["stop"] is not None
        or guard["gb"] <= 10
        or guard["min_free_swap_mib"] < 900
        or not 0 <= guard["swap_growth_mib"] <= 8
        or not 0 < guard["elapsed_s"] <= spec["guard"]["timeout_by_seconds"][str(duration)]
        or not 0 < guard["sampled_peak_mib"] < LIMIT
        or not 0 < guard["sum_rss_bytes"] == sum(guard["rss_at_peak_bytes"])
        or not 0 < len(guard["rss_at_peak_bytes"]) <= guard["processes"]
        or guard["sum_rss_bytes"] / MIB > guard["sampled_peak_mib"] + 0.0001
    ):
        raise ValueError("Invalid combined memory or launch guard")
    samples = duration * 16000 if duration else 18236246
    if (
        row["shape"] != [80, samples // 160 + 1]
        or row["word_count"] <= 0
        or set(row["files"]) != {"s2n", "s2b", "json"}
        or not all(
            re.fullmatch(r"[a-f0-9]{64}", s) for s in (row["mel"], row["transcript"], *row["files"].values())
        )
    ):
        raise ValueError("Missing exactness control")
    isolated = arm == "B" and duration != spec["decision"]["short_control_seconds"]
    if isolated != ("asr_worker" in row):
        raise ValueError("Wrong recognizer path")
    parent = row["stages"]
    validate_stages(parent, ("imports", "start", "asr_start", "asr_end", "finish"), guard["elapsed_s"])
    asr_s = parent["asr_end"][0] - parent["asr_start"][0]
    peak = max(guard["sum_rss_bytes"], parent["finish"][1])
    overlap = guard["concurrent_parent_bytes"]
    child_peak = 0
    if isolated:
        worker = row["asr_worker"]
        if worker["samples"] != samples or overlap <= 0 or guard["processes"] < 2:
            raise ValueError("Unverified process overlap")
        mel = worker["stages"]
        validate_stages(mel, ("mel_start", "mel_end", "hash_end", "finish"), asr_s)
        child_peak = max(mel["finish"][1], worker["reaped_peak"])
        peak = max(peak, overlap + child_peak)
    else:
        if overlap:
            raise ValueError("Unexpected child")
        original.measurements(row, index, spec, LOCK)
        mel = parent
    if not 0 < peak == guard["peak_bytes"] < LIMIT * MIB:
        raise ValueError("Invalid peak")
    return {
        "wall_s": guard["elapsed_s"],
        "asr_s": asr_s,
        "mel_s": mel["mel_end"][0] - mel["mel_start"][0],
        "peak_mib": peak / MIB,
        "simultaneous_peak_mib": guard["sum_rss_bytes"] / MIB,
        "parent_peak_mib": parent["finish"][1] / MIB,
        "asr_parent_overlap_mib": overlap / MIB,
        "asr_child_peak_mib": child_peak / MIB,
        "max_group_members": guard["processes"],
    }


def summarize(rows, spec, previous):
    if len(rows) != len(spec["order"]):
        raise ValueError("Incomplete trials")
    signatures = {}
    groups = defaultdict(list)
    checks = defaultdict(list)
    values = [metrics(row, spec, i) for i, row in enumerate(rows)]
    for i in range(0, len(rows), 2):
        first, second = rows[i : i + 2]
        if first["duration"] != second["duration"] or {first["arm"], second["arm"]} != {"A", "B"}:
            raise ValueError("Unpaired trial")
        duration = first["duration"]
        a, b = (i, i + 1) if first["arm"] == "A" else (i + 1, i)
        groups[duration].append((values[a], values[b]))
        for row in (first, second):
            identity = {key: row[key] for key in IDENTITY}
            checks[duration].append(signatures.setdefault(str(duration), identity) == identity)
            if duration in (0, 600):
                checks[duration].append(identity == previous[str(duration)])
            if duration == 0:
                checks[duration].append(
                    row["files"] == spec["reference"]
                    and row["transcript"] == spec["transcript"]
                    and row["word_count"] == spec["word_count"]
                )
    results = {k: original.compare(v, checks[k]) for k, v in groups.items()}
    rule = spec["decision"]
    memory = (
        results[0]["peak_ratio"] >= rule["min_full_median_rss_ratio"]
        and results[600]["peak_ratio"] >= rule["min_prefix_median_rss_ratio"]
    )
    exact = all(r["all_controls_exact"] for r in results.values())
    wall = all(
        results[k]["median_paired_delta"]["wall_s"] <= rule["max_median_paired_wall_delta_s"]
        for k in rule["wall_time_gate_seconds"]
    )
    return {
        "full": results[0],
        "prefix": results[600],
        "short": results[60],
        "identities": signatures,
        "sample_count": len(rows),
        "unique_recordings": 1,
        "swap_growth_mib": max(row["guard"]["swap_growth_mib"] for row in rows),
        "passed": memory and exact and wall,
        "exact": exact,
        "memory": memory,
        "wall": wall,
    }


def main(action):
    spec = read(trial.SPEC)
    if (
        digest(trial.SPEC) != LOCK
        or spec["prior_registration"] != original.LOCK
        or spec["order_registration"] != original.ORDER_LOCK
    ):
        raise ValueError("Changed registration")
    past = read(SPEC.with_name("results.json"))
    prior = past["summary"]["identities"]
    if action == "collect":
        if RESULT.exists():
            raise ValueError("Preserve previous results")
        rows = [read(trial.WORK / f"run-{i}.json") for i in range(len(spec["order"]))]
        packet = {
            "launches": rows,
            "installation": original.installation(),
            "summary": summarize(rows, spec, prior),
        }
        if packet["installation"] != past["installation"]:
            raise ValueError("Installed versions changed")
        write_json(RESULT, packet)
    packet = read(RESULT)
    summary = summarize(packet["launches"], spec, prior)
    if packet["summary"] != summary or packet["installation"] != past["installation"]:
        raise ValueError("Changed aggregate or environment")
    for key in ("full", "prefix", "short"):
        row = summary[key]
        print(
            key,
            "exact",
            row["all_controls_exact"],
            "peak_ratio",
            row["peak_ratio"],
            "paired_delta_s",
            row["median_paired_delta"]["wall_s"],
        )
    print("passed", summary["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("collect", "verify"))
    main(parser.parse_args().action)
