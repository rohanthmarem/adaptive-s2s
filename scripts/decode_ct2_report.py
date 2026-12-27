from __future__ import annotations

import argparse
import json
from collections import defaultdict
from statistics import median

from decode_ct2_study import (
    DEST,
    PERIOD,
    RUNS,
    build,
    key,
    layout,
    read,
    validate,
)
from decode_encoder_report import ci, costs
from decode_whisper_report import describe
from spoken_reasoning import ROOT, digest, encode, write_json

PACKETS = DEST.with_name("runs.jsonl")
SUMMARY = DEST.with_name("results.json")


def check_guard(record, index):
    if (
        record["stop"] is not None
        or record["status"] != 0
        or record["tag"] != f"profile-{index}"
        or not 0 < record["elapsed_s"] <= 40
        or record["swapouts"]
        or record["swap_growth_mib"]
        or record["initial_gib"] < 7.2
        or record["min_available_gib"] < 6.7
        or record["min_free_swap_mib"] < 900
        or record["peak_pressure"] != 1
        or record["peak_mib"] >= 755
        or record["cap_mib"] != 755
    ):
        raise ValueError("Disqualified CPU launch")


def gather():
    launches = defaultdict(list)
    for line in (build.WORK / "logs/guard.jsonl").read_text().splitlines():
        record = json.loads(line)
        launches[record["tag"]].append(record)
    rows = []
    for i in range(8):
        attempts = launches[f"profile-{i}"]
        if not attempts or any(not x["stop"] and x["status"] == 0 for x in attempts[:-1]):
            raise ValueError("Unregistered successful repeat")
        rows.append(read(RUNS / f"{i}.json") | {"attempts": attempts})
    return rows


def unique(rows):
    return [row for row in rows if not row["repeat"]]


def organize(spec, packets):
    if len(packets) != 8:
        raise ValueError("Incomplete study")
    arms = defaultdict(list)
    hashes, types = defaultdict(set), set()
    for index, packet in enumerate(packets):
        arm, repeat, cases = layout(index)
        if (packet["index"], packet["arm"], packet["repeat"]) != (index, arm, repeat):
            raise ValueError("Wrong launch order")
        if packet["protocol_sha256"] != digest(DEST):
            raise ValueError("Changed protocol")
        check_guard(packet["attempts"][-1], index)
        if any(not x["stop"] and x["status"] == 0 for x in packet["attempts"][:-1]):
            raise ValueError("Repeated successful launch")
        hashes[arm].add(packet["binary_sha256"])
        types.add(packet["compute_type"])
        for i, (row, case) in enumerate(zip([packet["warmup"], *packet["rows"]], cases, strict=True)):
            validate(row, case, arm == "profile")
            expected = case["recognition_sha256"] if i else spec["warmup_sha256"]
            arms[arm, repeat].append(
                row
                | {
                    "repeat": case.get("repeat", False),
                    "warmup": i == 0,
                    "parity": row["recognition_sha256"] == expected,
                }
            )
    if (
        hashes["wheel"] != {spec["build"]["binaries"][build.LIBRARY]}
        or len(hashes["profile"]) != 1
        or hashes["wheel"] == hashes["profile"]
    ):
        raise ValueError("Incorrect binaries")
    if len(types) != 1 or not next(iter(types)).startswith("int8"):
        raise ValueError("Compute type mismatch")
    return arms


def eligible_ms(stages, spec):
    return (
        sum(
            t
            for m, n, k, flags, _, t in stages["shapes"]
            if [m, n, k] in spec["eligible_mnk"] and flags == spec["eligible_flags"]
        )
        / 1e6
    )


def breakdown(rows, spec):
    traces = [row["profile"] for row in rows]
    usable = [eligible_ms(s, spec) for s in traces]
    ops = {}
    for name in spec["stages"]:
        ops[name] = {
            "calls": sum(s["calls"].get(name, 0) for s in traces),
            "inclusive_ms": describe([s["inclusive_ns"].get(name, 0) / 1e6 for s in traces]),
            "exclusive_ms": describe([s["exclusive_ns"].get(name, 0) / 1e6 for s in traces]),
        }
    shapes = defaultdict(list)
    for s in traces:
        for m, n, k, flags, calls, total in s["shapes"]:
            shapes[m, n, k, flags].append((calls, total / 1e6))
    return {
        "eligible_ms": describe(usable),
        "eligible_meeting_bootstrap_95_ms": ci(rows, usable, "meeting", spec["uncertainty"]),
        "shapes": [
            {
                "mnk_flags": list(signature),
                "windows": len(values),
                "calls": sum(c for c, _ in values),
                "total_ms_per_present_window": describe([v for _, v in values]),
            }
            for signature, values in sorted(shapes.items())
        ],
        "operations": ops,
    }


def report(spec, packets):
    arms = organize(spec, packets)
    gate = spec["gate"]
    hashes = defaultdict(set)
    for (name, _), rows in arms.items():
        for row in rows:
            hashes[name, key(row)].add(tuple(row["tensors"]))
    repeat_failed = [[arm, *clip] for (arm, clip), values in hashes.items() if len(values) != 1]
    measurements = []
    for i in range(2):
        wheel, profile = [[r for r in arms[name, i] if not r["warmup"]] for name in ("wheel", "profile")]
        if len(set(map(key, unique(wheel)))) != gate["unique"] or list(map(key, wheel)) != list(
            map(key, profile)
        ):
            raise ValueError("Expected 30 paired windows")
        native, measured = unique(wheel), unique(profile)
        costs_by_arm = {
            name: costs(rows, PERIOD // 1000) for name, rows in (("wheel", native), ("profile", measured))
        }
        drift = median(r["encoder_us"] for r in measured) / median(r["encoder_us"] for r in native) - 1
        scope = breakdown(measured, spec)
        measurements.append(
            {
                "repeat": i,
                "timing": costs_by_arm,
                "encoder_median_fraction_change": round(drift, 6),
                "matching_tensors_of_32": sum(
                    a["tensors"] == b["tensors"] for a, b in zip(wheel, profile, strict=True)
                ),
                "trace": scope,
                "passes": abs(drift) <= gate["max_encoder_median_drift_fraction"]
                and median(eligible_ms(r["profile"], spec) for r in measured)
                >= gate["min_eligible_median_ms_each_pass"],
            }
        )
    controls = [row for rows in arms.values() for row in rows]
    trials = [row for row in controls if not row["warmup"]]
    launches = [p["attempts"][-1] for p in packets]
    return {
        "protocol_sha256": digest(DEST),
        "runs_sha256": digest(PACKETS),
        "repeat_tensor_failures": repeat_failed,
        "measurements": measurements,
        "exact_recognitions": sum(r["parity"] for r in trials),
        "recorded_recognitions": len(trials),
        "warmup_exact": sum(r["parity"] for r in controls if r["warmup"]),
        "qualified_to_test_kernel": not repeat_failed
        and all(r["parity"] for r in controls)
        and all(m["passes"] for m in measurements),
        "resources": {
            "peak_mib": max(r["peak_mib"] for r in launches),
            "elapsed_s": round(sum(r["elapsed_s"] for r in launches), 3),
            "swapouts": sum(r["swapouts"] for r in launches),
            "max_pressure": max(r["peak_pressure"] for r in launches),
        },
    }


def main(action):
    spec = read(DEST)
    for rel, expected in spec["sources"].items():
        if digest(ROOT / rel) != expected:
            raise ValueError(f"Source mismatch {rel}")
    if action == "collect":
        if PACKETS.exists() or SUMMARY.exists():
            raise ValueError("Use verify for existing results")
        packets = gather()
        organize(spec, packets)
        PACKETS.write_text("".join(encode(row) + "\n" for row in packets))
        write_json(SUMMARY, report(spec, packets))
    results = report(spec, [json.loads(line) for line in PACKETS.read_text().splitlines()])
    if results != read(SUMMARY):
        raise ValueError("Changed summary")
    print(encode({k: v for k, v in results.items() if k != "measurements"}))
    for run in results["measurements"]:
        print(
            encode(
                {
                    "repeat": run["repeat"],
                    "matching_tensors": run["matching_tensors_of_32"],
                    "drift": run["encoder_median_fraction_change"],
                    "eligible_ms": run["trace"]["eligible_ms"],
                    "exclusive_median_ms": {
                        name: op["exclusive_ms"]["p50"] for name, op in run["trace"]["operations"].items()
                    },
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("collect", "verify"))
    main(parser.parse_args().action)
