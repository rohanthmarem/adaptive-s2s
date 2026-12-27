from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

from decode_whisper_confirm import FIRST, LOCK, RAW, config, key, protocol
from decode_whisper_probe import summarize
from decode_whisper_study import CONTROLS, DEST, ROOT, prompt_timings, read
from spoken_reasoning import digest, encode, sha, write_json

OUTPUT = LOCK.with_name("results.json")
SCHEDULE = "abdec7f2df8cee571baac827fdcc17cf717dfa11c50d456e09364dd12669b795"
BOOT = 4000
SEED = 20261227


def validate(packet, cases, registration, prompts):
    rows = packet["rows"]
    if packet["protocol_sha256"] != registration or len(rows) != 4:
        raise ValueError("Unexpected batch")
    limits = packet["resources"]
    if limits["peak_mib"] >= 755 or limits["swap_growth_mib"] or limits["elapsed_s"] > 40:
        raise ValueError("Out-of-budget measurement")
    for case, row in zip(cases, rows, strict=True):
        if key(row) != key(case) or row["order"] != case["order"]:
            raise ValueError("Wrong pause or arm order")
        if not all(isfinite(v) and v >= 0 for k, v in row.items() if k.endswith("_ms") and v is not None):
            raise ValueError("Invalid timing")
        if row["find_alignment_ms"] > row["alignment_ms"] or row["asr_ms"] < sum(
            row[k] for k in ("preview_ms", "encode_ms", "search_ms", "alignment_ms")
        ):
            raise ValueError("Nested timing inconsistency")
        ready = row["preview_at_ms"]
        if row["offered"] != (ready is not None):
            raise ValueError("Bad offer marker")
        if row["hit"]:
            if not row["offered"] or row["searches"] != 1 or row["alignments"] != 1 or not row["word_count"]:
                raise ValueError("Ineligible hit")
            if not isclose(row["lead_ms"], row["asr_ms"] - ready):
                raise ValueError("Bad lead")
        elif row["lead_ms"] != 0:
            raise ValueError("Miss credited")
    if summarize(rows, prompts) != packet["summary"]:
        raise ValueError("Unreproducible batch summary")


def percentile(values, p):
    a = sorted(values)
    at = (len(a) - 1) * p
    i = int(at)
    return round(a[i] + (a[min(i + 1, len(a) - 1)] - a[i]) * (at - i), 4)


def describe(values):
    return {
        "mean": round(mean(values), 4),
        "min": round(min(values), 4),
        "p50": round(median(values), 4),
        "p95": percentile(values, 0.95),
        "max": round(max(values), 4),
    }


def intervals(rows, prompts):
    grouped = defaultdict(list)
    for row in rows:
        cap = mean(min(row["lead_ms"], t) for t in prompts)
        net = 0.75 * cap - row["preview_ms"] - 40 * (row["offered"] - 0.75 * row["hit"])
        grouped[row["meeting"]].append((cap, net, row["asr_ms"] - row["baseline_ms"]))
    rng = random.Random(SEED)
    groups = list(grouped.values())
    samples = [[], [], []]
    for _ in range(BOOT):
        draw = [v for group in rng.choices(groups, k=len(groups)) for v in group]
        for series, column in zip(samples, zip(*draw, strict=True), strict=True):
            series.append(sum(column) / len(column))
    return {
        name: [percentile(vals, p) for p in (0.025, 0.975)]
        for name, vals in zip(
            ("gross_ms", "net_75pct_route_match_40ms_miss", "paired_probe_minus_baseline_ms"),
            samples,
            strict=True,
        )
    }


def panel(rows, prompts):
    summary = summarize(rows, prompts)
    paired = [r["asr_ms"] - r["baseline_ms"] for r in rows]
    return {
        **summary,
        "meeting_count": len({r["meeting"] for r in rows}),
        "skipped": sum(not r["offered"] for r in rows),
        "additional_search": sum(r["searches"] > 1 for r in rows),
        "under_100ms": sum(r["lead_ms"] < 100 for r in rows),
        "empirical_ms": {
            k: describe([r[k] for r in rows])
            for k in (
                "asr_ms",
                "baseline_ms",
                "encode_ms",
                "search_ms",
                "alignment_ms",
                "find_alignment_ms",
                "lead_ms",
                "preview_ms",
            )
        },
        "observed_paired_probe_minus_baseline_ms": describe(paired),
        "diagnostic_mean_without_largest_apparent_gain_ms": round(
            (sum(paired) - min(paired)) / (len(paired) - 1), 4
        ),
        "paired_probe_slower": sum(t > 0 for t in paired),
        "probe_minus_baseline_marginal_p95_ms": round(
            percentile([r["asr_ms"] for r in rows], 0.95)
            - percentile([r["baseline_ms"] for r in rows], 0.95),
            4,
        ),
        "exploratory_meeting_cluster_ci95": intervals(rows, prompts),
    }


def report(packets, *, full=False):
    plan = read(LOCK)
    if (
        digest(LOCK) != SCHEDULE
        or digest(DEST) != plan["primary_protocol"]
        or digest(FIRST) != plan["primary_result"]
    ):
        raise ValueError("Changed confirmation")
    first = read(FIRST)
    minimum = read(DEST)["evidence"]["q2_prompt_ms"]["min"]
    if max(row["lead_ms"] for batch in (first, *packets) for row in batch["rows"]) > minimum:
        raise ValueError("Full prompt distribution needed to reproduce prompt clipping")
    prompts = [minimum]
    if full:
        if plan != protocol() or digest(CONTROLS) != read(DEST)["sources"][str(CONTROLS.relative_to(ROOT))]:
            raise ValueError("Changed historical prompt cap or PCM")
        prompts = prompt_timings()
    validate(first, read(DEST)["evidence"]["pilot"][1:], digest(DEST), prompts)
    for i, (packet, batch) in enumerate(zip(packets, read(LOCK)["batches"], strict=True)):
        validate(packet, batch[1:], batch_hash(i), prompts)
    combined = [r for packet in packets for r in packet["rows"]]
    confirm = combined[:26]
    unique = first["rows"] + confirm
    if len(set(map(key, unique))) != 30:
        raise ValueError("Duplicate pause")
    repeat = []
    for prior, later in zip(first["rows"][::2], combined[26:], strict=True):
        if key(prior) != key(later) or prior["order"] != later["order"][::-1]:
            raise ValueError("Unmatched repeat")
        repeat.append(
            {
                "meeting": later["meeting"],
                "tick": later["tick"],
                "exact_recognition": prior["recognition_sha256"] == later["recognition_sha256"],
                "lead_change_ms": round(later["lead_ms"] - prior["lead_ms"], 4),
            }
        )
    test = panel(confirm, prompts)
    resources = [packet["resources"] for packet in (first, *packets)]
    return {
        "registration": SCHEDULE,
        "source": digest(Path(__file__)),
        "batches": packets,
        "opportunity_only": True,
        "generated_llm_or_audio": False,
        "exploratory_bootstrap": {"unit": "meeting", "seed": SEED, "replicates": BOOT},
        "confirmation": test,
        "unique": panel(unique, prompts),
        "reverse_order_checks": repeat,
        "stop_before_live": min(test["gross_ms"], test["net_75pct_route_match_40ms_miss"]) < 100,
        "resource_totals": {
            "peak_mib": max(r["peak_mib"] for r in resources),
            "swap_growth_mib": sum(r["swap_growth_mib"] for r in resources),
            "payload_wall_s": round(sum(r["elapsed_s"] for r in resources), 3),
        },
    }


def batch_hash(index):
    return sha(
        (
            json.dumps(config(index), ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("collect", "verify"))
    action = parser.parse_args().action
    if action == "collect":
        packets = [read(RAW / f"result-{i}.json") for i in range(7)]
    else:
        packets = read(OUTPUT)["batches"]
    result = report(packets, full=action == "collect")
    if action == "collect" and not OUTPUT.exists():
        write_json(OUTPUT, result)
    if result != read(OUTPUT):
        raise ValueError("Inconsistent recorded outcome")
    print(encode({k: v for k, v in result.items() if k != "batches"}))


if __name__ == "__main__":
    main()
