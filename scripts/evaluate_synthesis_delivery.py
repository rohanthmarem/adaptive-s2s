from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict

import numpy as np
import soxr
from benchmark_synthesis_delivery import ASR, OUTPUT_RATE, development_plan, digest, holdout_plan, prior_records, rows
from check_synthesis_contour import NUMBER_WORDS, acoustics, matched, median_st, recognize, regions, waveform
from rapidfuzz.distance import Levenshtein
from summarize_synthesis_contour import compare_voices, describe, nearest_voices, rounded
from synthesis_study import (
    PRIOR, PRIOR_MISSES, PROFILES, STUDY, matched_arm, select_profile, source_profile,
)

from adaptive_s2s.textutil import tokens


def new_edits(text, reference, candidate):
    def normalized(sentence):
        return [NUMBER_WORDS.get(w, w) for w in tokens(sentence)]

    source = normalized(text)

    def edits(transcript):
        heard = normalized(transcript)
        return Counter(
            (op.tag, op.src_pos, None if op.tag == "delete" else heard[op.dest_pos])
            for op in Levenshtein.editops(source, heard)
        )

    return (edits(candidate) - edits(reference)).total()


def align(reference, candidate):
    for field in ("key", "text", "voice", "input_sha256", "raw_samples", "engine_speed"):
        if candidate[field] != reference[field]:
            raise ValueError(f"{reference['key']} has mismatched {field}")


def peak16(audio):
    signal = soxr.resample(audio, OUTPUT_RATE, 16 * OUTPUT_RATE, quality="VHQ")
    return float(np.abs(signal).max())


def transcripts(path, model):
    return {r["pcm_sha256"]: r["transcript"] for r in rows(path / f"{model}.jsonl")}


def stage_records(stage):
    folder = STUDY / stage
    observations = rows(folder / "contour/renders.jsonl")
    expected = list(development_plan() if stage == "development" else holdout_plan())
    records = {(row["key"], row["arm"]): row for row in observations}
    if len(records) != len(observations) or len(records) != len(expected):
        raise ValueError("Duplicate or incomplete delivery experiment")
    for case in expected:
        record = records[case["key"], case["arm"]]
        if any(record[k] != v for k, v in case.items()):
            raise ValueError("Unexpected test condition")
    text = {m: transcripts(folder, m) for m in ASR}
    if stage == "development":
        previous = prior_records()
        for m in ASR:
            if (PRIOR / f"{m}.json").read_bytes() != (folder / f"{m}.json").read_bytes():
                raise ValueError("The reference used a different recognizer")
            text[m].update(transcripts(PRIOR, m))
        for key in sorted({row["key"] for row in observations}):
            for direction in ("h", "u"):
                old = previous[key, "hold_" + direction]
                records[key, "old_" + direction] = old | {"arm": "old_" + direction}
    return records, text


def measure(stage):
    records, texts = stage_records(stage)
    data = []
    for key in sorted({key for key, _ in records}):
        signals = {}
        order = [arm for k, arm in records if k == key]
        order.sort(key=lambda arm: arm not in ("fixed", "speed_h", "speed_u"))
        for arm in order:
            clip = records[key, arm]
            path = PRIOR if stage == "development" and arm.startswith("old_") else STUDY / stage
            pcm = waveform(path, clip)
            signal = acoustics(pcm, clip["trimmed_head"], clip["raw_samples"])
            signals[arm] = signal
            ref = arm if arm.startswith("speed_") else matched_arm(arm)
            origin = records[key, ref]
            align(origin, clip)
            row = {field: clip[field] for field in (
                "key", "split", "voice", "index", "text", "swap", "arm", "phonemes", "control", "engine_speed",
                "raw_samples", "trimmed_head", "samples", "pcm_sha256",
            )}
            row.update(
                reference=ref, reference_pcm_sha256=origin["pcm_sha256"], peak_16x=peak16(pcm),
                embedding=signal["embedding"], rms_db=signal["rms_db"],
                opening_pitch_st=median_st(signal["f0"][regions(signal)["opening"]]),
                **matched(signals[ref], signal),
            )
            for model, decoded in texts.items():
                heard = decoded[clip["pcm_sha256"]]
                before = decoded[origin["pcm_sha256"]]
                counts = recognize(clip["text"], heard)
                row.update({model + "_" + k: v for k, v in counts.items()})
                row[model + "_new_edits"] = new_edits(clip["text"], before, heard)
            data.append(row)
    enrollment = [row for row in data if row["split"] != "short"]
    for row, (nearest, _) in zip(data, nearest_voices(data, enrollment), strict=True):
        row["pooled"] = nearest
    groups = defaultdict(list)
    for row in data:
        groups[row["split"]].append(row)
    for group, subset in groups.items():
        compare_voices(subset, groups["main"] if group == "short" else subset)
    return data


def label(row, profile):
    return source_profile(profile, row["phonemes"]) if profile in PROFILES else profile


def comparison(data, profile):
    records = {(r["key"], r["arm"]): r for r in data}
    candidates, reference, pairs, shuffled = [], [], [], []
    for fixed in (r for r in data if r["arm"] == "fixed"):
        key = fixed["key"]
        h, u = (records[key, label(fixed, profile) + "_" + direction] for direction in ("h", "u"))
        for row in (h, u):
            candidates.append(row)
            reference.append(records[key, row["reference"]])
        if fixed["split"] == "short" or None in (h["opening_pitch_st"], u["opening_pitch_st"]):
            continue
        delta = u["opening_pitch_st"] - h["opening_pitch_st"]
        pairs.append(delta)
        shuffled.append(-delta if fixed["swap"] else delta)
    report = dict(
        clips=len(candidates), pairs=len(pairs), mean_opening_st=float(np.mean(pairs)),
        positive=sum(v > 0 for v in pairs), shuffled_mean_st=float(np.mean(shuffled)),
        shuffled_positive=sum(v > 0 for v in shuffled),
    )
    if profile == "speed":
        return report
    miss = next((r for r in candidates if r["key"] == PRIOR_MISSES[0] and r["arm"].endswith("_h")), None)
    report.update(
        miss_recovered=miss["whisper_number_normalized_errors"] == 0 if miss else None,
        new_whisper_errors=sum(r["whisper_new_edits"] for r in candidates),
        speaker_swaps=sum(r["same_text_voice"] != r["voice"] for r in candidates),
        nearest_correct=sum(r["pooled"] == r["voice"] for r in candidates),
        nearest_retained=sum(r["pooled"] == base["pooled"] for r, base in zip(candidates, reference, strict=True)),
        active_overrange=sum(r["peak_16x"] >= 1 for r in candidates if r["control"]),
        peak16_overrange=sum(r["peak_16x"] >= 1 for r in candidates),
        ctc_worse_at_both_offsets=sum(bool(r["ctc_new_edits"] and r["ctc_shifted_new_edits"]) for r in candidates),
        lost_ms=describe(r["lost_ms"] for r in candidates), words=sum(r["whisper_words"] for r in candidates),
    )
    for model in ASR:
        report[model] = dict(
            errors=sum(r[model + "_errors"] for r in candidates),
            reference_errors=sum(r[model + "_errors"] for r in reference),
            number_normalized=sum(r[model + "_number_normalized_errors"] for r in candidates),
            reference_normalized=sum(r[model + "_number_normalized_errors"] for r in reference),
            new_edit_clips=sum(r[model + "_new_edits"] > 0 for r in candidates),
            changed_transcripts=sum(
                tokens(a[model + "_transcript"]) != tokens(b[model + "_transcript"])
                for a, b in zip(candidates, reference, strict=True)
            ),
        )
    return report


def summarize(stage):
    data = measure(stage)
    directory = STUDY / stage
    metadata = json.loads((directory / "contour/config.json").read_text())
    report = dict(
        config=metadata, human_ratings=0, observations=len(data),
        recognizers={m: json.loads((directory / f"{m}.json").read_text()) for m in ASR},
    )
    if stage == "development":
        scores = {name: comparison(data, name) for name in ("old", *PROFILES)}
        profile, qualifies = select_profile(scores)
        report.update(comparisons=scores, profile=profile, qualifies=qualifies)
    else:
        for group in ("unseen", "returning", "all"):
            subset = [r for r in data if group == "all" or r["split"] == group]
            report[group] = {name: comparison(subset, name) for name in ("old", "hold", "both", "speed")}
    columns = dict.fromkeys(k for row in data for k in row if k != "embedding")
    table = directory / "observations.csv"
    with table.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rounded(row) for row in sorted(data, key=lambda r: (r["key"], r["arm"])))
    report["table_sha256"] = digest(table)
    result = directory / "summary.json"
    result.write_text(json.dumps(rounded(report), indent=2, allow_nan=False) + "\n")
    print(result, len(data), report.get("profile"), report.get("qualifies"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare paired waveforms and independent recognizers at identical speed")
    parser.add_argument("stage", choices=("development", "holdout"))
    summarize(parser.parse_args().stage)
