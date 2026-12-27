from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

from decode_encoder_study import FROZEN, RAW, key, read
from decode_whisper_report import describe, percentile
from spoken_reasoning import digest, encode, write_json

LOCK = "02039c109b2d9a004746159e4b227e1468d12af5ea8999f2f0c597798d4e94ce"
PACKETS = FROZEN.with_name("runs.jsonl")
OUTPUT = FROZEN.with_name("results.json")
STAGES = ("wall_us", "cpu_us", "encoder_us", "search_us", "alignment_us")


def check_trace(trace, case, period):
    if key(trace) != key(case) or not re.fullmatch("[a-f0-9]{64}", trace["recognition_sha256"]):
        raise ValueError("Unexpected recognition identity")
    if (
        trace["word_count"] < 0
        or trace["passes"] < 1
        or any(type(trace[k]) is not int or trace[k] < 0 for k in STAGES)
    ):
        raise ValueError("Invalid ASR counters")
    duration = trace["wall_us"]
    if not duration or sum(trace[k] for k in STAGES[2:]) > duration + 2:
        raise ValueError("ASR stages exceed request")
    delays = trace["lateness_us"]
    if not len(delays) * period <= duration <= (len(delays) + 1) * period:
        raise ValueError("Missing timer observations")
    if any(type(t) is not int or t < 0 or t > duration - (i + 1) * period + 1 for i, t in enumerate(delays)):
        raise ValueError("Deadline outside recognition window")


def organize(spec, packets):
    if len(packets) != 3 * len(spec["blocks"]):
        raise ValueError("Incomplete comparison")
    data = defaultdict(list)
    kinds = set()
    for index, packet in enumerate(packets):
        b = index // 3
        block = spec["blocks"][b]
        threads = block["order"][index % 3]
        if packet["index"] != index or packet["protocol_sha256"] != LOCK or packet["threads"] != threads:
            raise ValueError("Mismatched arm order or registration")
        kinds.add(packet["compute_type"])
        resources = packet["resources"]
        if (
            resources["peak_mib"] >= 755
            or resources["swap_growth_mib"]
            or not 0 < resources["elapsed_s"] <= 40
        ):
            raise ValueError("Unqualified launch")
        period = spec["timer_period_ns"] // 1000
        check_trace(packet["warmup"], spec["warmup"], period)
        for row, case in zip(packet["rows"], block["cases"], strict=True):
            check_trace(row, case, period)
            data[threads].append(
                {
                    **row,
                    "block": b,
                    "repeat": case["repeat"],
                    "parity": row["recognition_sha256"] == case["recognition_sha256"],
                }
            )
    if len(kinds) != 1 or not str(next(iter(kinds))).startswith("int8"):
        raise ValueError("Changed compute type")
    return data


def ticks(delays, period):
    return {
        "n": len(delays),
        "p95_us": percentile(delays, 0.95),
        "max_us": max(delays),
        "full_period_misses": sum(t >= period for t in delays),
        "misses_per_1000": round(1000 * sum(t >= period for t in delays) / len(delays), 4),
    }


def costs(rows, period):
    return {
        "n": len(rows),
        "stages_ms": {k[:-3]: describe([r[k] / 1000 for r in rows]) for k in STAGES},
        "scheduler": ticks([t for row in rows for t in row["lateness_us"]], period),
        "cpu_s": round(sum(r["cpu_us"] for r in rows) / 1e6, 6),
        "cpu_over_wall": round(sum(r["cpu_us"] for r in rows) / sum(r["wall_us"] for r in rows), 4),
        "multiple_passes": sum(r["passes"] > 1 for r in rows),
    }


def ci(rows, gains, field, settings):
    groups = defaultdict(list)
    for row, gain in zip(rows, gains, strict=True):
        groups[row[field]].append(gain)
    units = list(groups.values())
    rng = random.Random(settings["seed"])
    draws = [
        median(v for group in rng.choices(units, k=len(units)) for v in group)
        for _ in range(settings["replicates"])
    ]
    return [percentile(draws, p) for p in (0.025, 0.975)]


def contrast(base, alternate, spec):
    gate = spec["gate"]
    period = spec["timer_period_ns"] // 1000
    if any(key(a) != key(b) for a, b in zip(base, alternate, strict=True)):
        raise ValueError("Not paired")
    matched = [(a, b) for a, b in zip(base, alternate, strict=True) if not a["repeat"]]
    aa, bb = zip(*matched, strict=True)
    if len(matched) != gate["unique_windows"] or len(set(map(key, aa))) != len(aa):
        raise ValueError("Duplicated primary window")
    errors = [list(key(r)) for r in alternate if not r["parity"]]
    gains = [(a["wall_us"] - b["wall_us"]) / 1000 for a, b in matched]
    encoder = [(a["encoder_us"] - b["encoder_us"]) / 1000 for a, b in matched]
    baseline, observed = costs(aa, period), costs(bb, period)
    p95 = observed["stages_ms"]["wall"]["p95"] - baseline["stages_ms"]["wall"]["p95"]
    cpu = sum(b["cpu_us"] for b in bb) / sum(a["cpu_us"] for a in aa)
    left, right = baseline["scheduler"], observed["scheduler"]
    timer = right["p95_us"] - left["p95_us"]
    missed = right["full_period_misses"] - left["full_period_misses"]
    checks = {
        "all_text_and_word_times_exact": all(r["parity"] for r in base) and not errors,
        "median_gain": median(gains) >= gate["min_median_gain_ms"],
        "tail": p95 <= gate["max_marginal_asr_p95_regression_ms"],
        "cpu": cpu <= gate["max_mean_cpu_ratio"],
        "timer_p95": timer <= gate["max_timer_p95_increase_us"],
        "timer_misses": missed <= gate["max_additional_full_period_misses"],
    }
    exposure = [min(len(a["lateness_us"]), len(b["lateness_us"])) for a, b in matched]
    return {
        "gate": checks,
        "pass": all(checks.values()),
        "mismatched_windows": errors,
        "observed": observed,
        "total_exact_vs_archive": len(alternate) - len(errors),
        "paired_faster": sum(t > 0 for t in gains),
        "paired_slower": sum(t < 0 for t in gains),
        "paired_gain_ms": describe(gains),
        "paired_encoder_gain_ms": describe(encoder),
        "marginal_p95_change_ms": round(p95, 4),
        "cpu_ratio": round(cpu, 5),
        "timer_p95_change_us": round(timer, 4),
        "extra_misses": missed,
        "paired_median_ci95_ms": {
            unit: ci(aa, gains, unit, spec["uncertainty"])
            for unit in spec["uncertainty"]["paired_median_bootstrap"]
        },
        "diagnostic_equal_timer_exposure": [
            ticks([t for r, n in zip(panel, exposure, strict=True) for t in r["lateness_us"][:n]], period)
            for panel in (aa, bb)
        ],
        "diagnostic_first_six_blocks_median_ms": round(
            median(t for t, a in zip(gains, aa, strict=True) if a["block"] < 6), 4
        ),
        "diagnostic_block_medians_ms": [
            round(median(t for t, a in zip(gains, aa, strict=True) if a["block"] == block), 4)
            for block in range(gate["complete_blocks"])
        ],
        "diagnostic_slowest": [
            {"meeting": a["meeting"], "tick": a["tick"], "gain_ms": gain}
            for gain, a in sorted(zip(gains, aa, strict=True), key=lambda pair: pair[0])[:3]
        ],
    }


def summary(packets):
    if digest(FROZEN) != LOCK:
        raise ValueError("Registration changed")
    spec = read(FROZEN)
    by_arm = organize(spec, packets)
    ref = by_arm[spec["reference_threads"]]
    period = spec["timer_period_ns"] // 1000
    arms = {str(k): contrast(ref, by_arm[k], spec) for k in spec["candidate_threads"]}
    passed = [int(k) for k, v in arms.items() if v["pass"]]
    two_vs_four = [
        (four["wall_us"] - two["wall_us"]) / 1000
        for two, four in zip(by_arm[2], by_arm[4], strict=True)
        if not two["repeat"]
    ]
    return {
        "protocol": LOCK,
        "script": digest(Path(__file__)),
        "packets": digest(PACKETS),
        "reference": costs([r for r in ref if not r["repeat"]], period),
        "reference_hash_mismatches": [list(key(r)) for r in ref if not r["parity"]],
        "candidates": arms,
        "diagnostic_gain_of_two_over_four_ms": describe(two_vs_four),
        "diagnostic_faster_two_than_four": sum(t > 0 for t in two_vs_four),
        "chosen_cpu_threads": min(passed) if passed else None,
        "compute_type": packets[0]["compute_type"],
        "resources": {
            "launches": len(packets),
            "payload_wall_s": round(sum(p["resources"]["elapsed_s"] for p in packets), 3),
            "peak_mib": max(p["resources"]["peak_mib"] for p in packets),
            "swap_growth_mib": sum(p["resources"]["swap_growth_mib"] for p in packets),
            "cpu_s_warmups": round(sum(p["warmup"]["cpu_us"] for p in packets) / 1e6, 6),
            "cpu_s_all_measurements": round(sum(r["cpu_us"] for p in packets for r in p["rows"]) / 1e6, 6),
            "warmup_recognition_hashes": len({p["warmup"]["recognition_sha256"] for p in packets}),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("collect", "verify"))
    action = parser.parse_args().action
    if action == "collect":
        raw = [read(RAW / f"run-{i:02d}.json") for i in range(24)]
        organize(read(FROZEN), raw)
        content = "".join(encode(row) + "\n" for row in raw)
        if not PACKETS.exists():
            PACKETS.write_text(content)
        if PACKETS.read_text() != content:
            raise ValueError("Raw runs changed")
    packets = [json.loads(line) for line in PACKETS.read_text().splitlines()]
    result = summary(packets)
    if action == "collect" and not OUTPUT.exists():
        write_json(OUTPUT, result)
    if read(OUTPUT) != result:
        raise ValueError("Inconsistent encoder report")
    print(encode(result))


if __name__ == "__main__":
    main()
