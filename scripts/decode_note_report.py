from __future__ import annotations

import argparse
import re
from collections import defaultdict
from importlib.metadata import distribution, version
from statistics import median

from decode_note_study import (
    LIMIT,
    SPEC,
    WORK,
    digest,
    read,
    write_json,
)

LOCK = "8d1c02cefc14c8ecc7485502b3ed4b5f6fa0f18d355d8f4e7815b63561984445"
ORDER_LOCK = "f70cb42688c94bd76f91e9820f2d3edca1e1ba19c09a916c0b45345f378528a6"
EVENTS = ("imports", "start", "asr_start", "mel_start", "mel_end", "hash_end", "asr_end", "finish")


def measurements(row, index, spec, lock):
    duration, arm = spec["order"][index]
    if row["registration"] != lock or (row["index"], row["duration"], row["arm"]) != (index, duration, arm):
        raise ValueError("Out of order or unregistered arm")
    guard = row["guard"]
    if (
        guard["index"] != index
        or guard["returncode"]
        or guard["stop"] is not None
        or guard["gb"] <= 10
        or not 0 <= guard["swap_growth_mib"] <= 8
        or not 0 < guard["sampled_peak_mib"] < LIMIT
        or guard["min_free_swap_mib"] < 900
        or not 0 < guard["elapsed_s"] <= spec["guard"]["max_s"]
    ):
        raise ValueError("Unqualified launch")
    if row["shape"] != [80, duration * 100 + 1 if duration else 113977]:
        raise ValueError("Unexpected feature shape")
    if (
        set(row["files"]) != {"json", "s2n", "s2b"}
        or not all(
            re.fullmatch("[a-f0-9]{64}", s) for s in (row["mel"], row["transcript"], *row["files"].values())
        )
        or row["word_count"] <= 0
    ):
        raise ValueError("Missing identity checks")
    stamps = row["stages"]
    previous = (0, 0)
    for name in EVENTS:
        elapsed, rss = stamps[name]
        if not (previous[0] <= elapsed <= guard["elapsed_s"] and previous[1] <= rss < LIMIT * 2**20):
            raise ValueError("Invalid stage high-water marks")
        previous = (elapsed, rss)

    def t(k):
        return stamps[k][0]

    return {
        "wall_s": guard["elapsed_s"],
        "asr_s": t("asr_end") - t("asr_start"),
        "mel_s": t("mel_end") - t("mel_start"),
        "including_voice_s": t("finish") - t("start"),
        "downstream_s": t("finish") - t("asr_end"),
        "peak_mib": stamps["finish"][1] / 2**20,
        "before_mel_peak_mib": stamps["mel_start"][1] / 2**20,
        "through_mel_peak_mib": stamps["mel_end"][1] / 2**20,
    }


def compare(pairs, checks):
    baseline, candidate = zip(*pairs, strict=True)

    def centers(rows):
        return {k: round(median(r[k] for r in rows), 6) for k in rows[0]}

    a, b = centers(baseline), centers(candidate)
    differences = [{k: round(right[k] - left[k], 6) for k in left} for left, right in pairs]
    delta = centers(differences)
    return {
        "pairs": len(pairs),
        "baseline_median": a,
        "bounded_median": b,
        "median_paired_delta": delta,
        "wall_delta_s": [d["wall_s"] for d in differences],
        "bounded_faster": sum(d["wall_s"] < 0 for d in differences),
        "peak_ratio": round(a["peak_mib"] / b["peak_mib"], 6),
        "peak_reduction_pct": round(100 * (1 - b["peak_mib"] / a["peak_mib"]), 4),
        "all_controls_exact": all(checks),
    }


def summarize(rows, spec, lock):
    if len(rows) != len(spec["order"]):
        raise ValueError("Incomplete trials")
    values = [measurements(row, i, spec, lock) for i, row in enumerate(rows)]
    identity = {}
    groups, checks = defaultdict(list), defaultdict(list)
    for i in range(0, len(rows), 2):
        first, second = rows[i : i + 2]
        if first["duration"] != second["duration"] or {first["arm"], second["arm"]} != {"A", "B"}:
            raise ValueError("Missing paired baseline")
        seconds = first["duration"]
        a, b = (i, i + 1) if first["arm"] == "A" else (i + 1, i)
        groups[seconds].append((values[a], values[b]))
        for row in (first, second):
            signatures = {k: row[k] for k in ("transcript", "word_count", "mel", "files")}
            checks[seconds].append(identity.setdefault(seconds, signatures) == signatures)
            if seconds == 0:
                checks[seconds].append(
                    row["files"] == spec["reference"]
                    and row["transcript"] == spec["transcript"]
                    and row["word_count"] == spec["word_count"]
                )
    full = compare(groups[0], checks[0])
    short = compare(groups[600], checks[600])
    rule = spec["decision"]
    passed = (
        full["peak_ratio"] >= rule["min_full_median_rss_ratio"]
        and short["peak_ratio"] >= rule.get("min_prefix_median_rss_ratio", 1)
        and all(
            s["all_controls_exact"]
            and s["median_paired_delta"]["wall_s"] <= rule["max_median_paired_wall_delta_s"]
            for s in (full, short)
        )
    )
    return {
        "full": full,
        "prefix": short,
        "passed": passed,
        "sample_count": len(rows),
        "identities": {str(k): v for k, v in identity.items()},
        "unique_recordings": 1,
        "swap_growth_mib": max(r["guard"]["swap_growth_mib"] for r in rows),
    }


def installation():
    package = distribution("faster-whisper")
    names = ("numpy", "faster-whisper", "ctranslate2", "torch", "soundfile", "soxr")
    return {
        "packages": {name: version(name) for name in names},
        "faster_whisper": {
            filename: digest(package.locate_file("faster_whisper/" + filename))
            for filename in ("feature_extractor.py", "transcribe.py")
        },
    }


def main(action, serial):
    lock = ORDER_LOCK if serial else LOCK
    path = SPEC.with_name("order_protocol.json") if serial else SPEC
    dest = SPEC.with_name("order_results.json" if serial else "results.json")
    work = WORK / "order" if serial else WORK
    if digest(path) != lock:
        raise ValueError("Changed note benchmark")
    spec = read(path)
    if action == "collect":
        if dest.exists():
            raise ValueError("Do not overwrite existing results")
        rows = [read(work / f"run-{i}.json") for i in range(len(spec["order"]))]
        write_json(
            dest, {"launches": rows, "summary": summarize(rows, spec, lock), "installation": installation()}
        )
    packet = read(dest)
    result = summarize(packet["launches"], spec, lock)
    if result != packet["summary"]:
        raise ValueError("Changed aggregate")
    if serial:
        prior = read(SPEC.with_name("results.json"))
        if (
            spec["prior_registration"] != LOCK
            or prior["summary"]["identities"] != result["identities"]
            or prior["installation"] != packet["installation"]
        ):
            raise ValueError("Changed reference between studies")
    for name in ("full", "prefix"):
        summary = result[name]
        print(
            name,
            "exact",
            summary["all_controls_exact"],
            "peak_ratio",
            summary["peak_ratio"],
            "paired_delta_s",
            summary["median_paired_delta"]["wall_s"],
        )
    print("passed", result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("collect", "verify"))
    parser.add_argument("--serial", action="store_true")
    args = parser.parse_args()
    main(args.action, args.serial)
