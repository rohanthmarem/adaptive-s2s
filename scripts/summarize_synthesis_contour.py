from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from benchmark_synthesis_contour import BACKENDS, DESTINATION, OUTPUT_RATE, SEED, SPEAKERS, TEXTS, VOICES, rows
from build_synthesis_contour import MIN_PITCH_HZ, PROFILE
from check_synthesis_contour import acoustics, matched, median_st, recognize, regions, validated, waveform

from adaptive_s2s.textutil import tokens
from inkling_duplex.synthesis_contour import FULL_PHONEMES, MIN_PHONEMES, PEAK_LIMIT, PEAK_OVERSAMPLE

ARMS = ("fixed", "speed_h", "speed_u", "hold_h", "hold_u", "both_h", "both_u")
ASR = ("ctc", "whisper")
SOURCES = {
    "kokoro_predictor": "https://github.com/hexgrad/kokoro/blob/main/kokoro/model.py#L80-L112",
    "kokoro_decoder": "https://github.com/hexgrad/kokoro/blob/main/kokoro/istftnet.py#L381-L395",
    "kokoro_onnx": "https://github.com/thewh1teagle/kokoro-onnx/blob/main/src/kokoro_onnx/__init__.py",
    "short_input_caveat": "https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md",
    "styletts2": "https://arxiv.org/abs/2306.07691",
    "fastpitch": "https://arxiv.org/abs/2006.06873",
    "temporal_control": "https://arxiv.org/abs/2106.08352",
    "resize": "https://onnx.ai/onnx/operators/onnx__Resize.html",
    "normalized_difference": "https://www.cs.otago.ac.nz/graphics/Geoff/tartini/papers/A_Smarter_Way_to_Find_Pitch.pdf",
    "speaker_cepstra": "https://www.cs.toronto.edu/~frank/csc401/readings/ReynoldsRose.pdf",
    "intersample_peaks": "https://www.itu.int/rec/R-REC-BS.1770/en",
    "warning_urgency": "https://journals.sagepub.com/doi/10.1518/0018720024494810",
    "counseling_correlations": "https://www.isca-archive.org/interspeech_2014/xiao14_interspeech.html",
    "observer_listener_disagreement": "https://www.isca-archive.org/interspeech_2023/tao23b_interspeech.html",
    "synthetic_speech_naturalness": "https://pubmed.ncbi.nlm.nih.gov/31306599/",
    "speaker_identity": "https://www.isca-archive.org/interspeech_2009/gaudrain09_interspeech.html",
    "ctc_encoder_stride": "https://arxiv.org/pdf/2006.11477#page=4",
}


def describe(values):
    data = [v for v in values if v is not None]
    if not data:
        return {"n": 0}
    return dict(
        n=len(data), mean=float(np.mean(data)), median=float(np.median(data)),
        p90=float(np.percentile(data, 90)), min=float(np.min(data)), max=float(np.max(data)),
    )


def original_arm(arm):
    return "speed_" + arm[-1] if arm.startswith("both_") else arm


def acoustic_reference(arm):
    return original_arm(arm) if arm.startswith("both_") else "fixed"


def controls(cases):
    checks = Counter()
    for case in cases.values():
        plain, neutral = case["reference", "fixed"], case["contour", "fixed"]
        negative, = [v for (b, a), v in case.items() if b == "contour" and a.startswith("negative_")]
        checks[negative["arm"]] += 1
        for (backend, arm), clip in case.items():
            feeds = clip["input_sha256"]
            for name in ("tokens", "style"):
                if feeds[name] != plain["input_sha256"][name]:
                    raise ValueError(f"Differing {name} in {clip['file']}")
            if backend == "reference":
                if clip["control"] is not None:
                    raise ValueError("Unexpected control on baseline")
            else:
                source = original_arm(arm) if arm.startswith(("speed_", "both_")) else "fixed"
                expected = case["reference", source]
                if feeds != expected["input_sha256"] or clip["raw_samples"] != expected["raw_samples"]:
                    raise ValueError(f"Changed token, voice or duration input for {clip['file']}")
                if arm.startswith(("both_", "hold_")):
                    applied = clip["control"] != 0
                    if not applied and clip["pcm_sha256"] != expected["pcm_sha256"]:
                        raise ValueError(f"Bypassed contour changed {clip['file']}")
                    if applied and (clip["control"] > 0) != arm.endswith("_u"):
                        raise ValueError(f"Reversed contour request {clip['file']}")
                    checks["requested_total"] += 1
                    checks["active_total"] += applied
                    checks["active_pcm_changed"] += applied and clip["pcm_sha256"] != expected["pcm_sha256"]
                    checks["active_trim_changed"] += applied and clip["samples"] != expected["samples"]
                    checks["bypassed_short_exact"] += not applied and clip["pcm_sha256"] == expected["pcm_sha256"]
                    checks["active_attenuated"] += applied and clip["gain"] < 1
                elif clip["control"] != 0 or any(clip[k] != expected[k] for k in ("raw_sha256", "pcm_sha256")):
                    raise ValueError(f"Baseline mismatch on neutral control {clip['file']}")
                else:
                    checks["neutral_and_speed_exact"] += 1
        for suffix in ("h", "u"):
            held = case["reference", "hold_" + suffix]
            speed = case["reference", "speed_" + suffix]
            checks["stock_held_total"] += 1
            checks["stock_held_inputs_exact"] += held["input_sha256"] == plain["input_sha256"]
            checks["stock_held_pcm_exact"] += held["pcm_sha256"] == plain["pcm_sha256"]
            checks["stock_held_raw_exact"] += held["raw_sha256"] == plain["raw_sha256"]
            checks["stock_speed_input_changed"] += speed["input_sha256"]["speed"] != plain["input_sha256"]["speed"]
            checks["stock_speed_duration_changed"] += speed["raw_samples"] != plain["raw_samples"]
        checks["negative_pcm_exact"] += negative["pcm_sha256"] == neutral["pcm_sha256"]
    return dict(checks)


def unmatched_peak(first, second):
    peak = 0.0
    for (start, pcm), (other, reference) in ((first, second), (second, first)):
        extra_start = max(0, other - start)
        extra_end = max(0, start + len(pcm) - other - len(reference))
        if extra_start:
            peak = max(peak, float(np.abs(pcm[:extra_start]).max()))
        if extra_end:
            peak = max(peak, float(np.abs(pcm[-extra_end:]).max()))
    return float(20 * np.log10(peak)) if peak else None


def measurements(directory, cases, transcripts):
    result = []
    for case in cases.values():
        signals, rendered = {}, {}
        negative, = [r for r in case.values() if r["arm"].startswith("negative_")]
        for arm in ARMS:
            clip = case["contour", arm]
            audio = waveform(directory, clip)
            rendered[arm] = clip["trimmed_head"], audio
            signal = acoustics(audio, clip["trimmed_head"], clip["raw_samples"])
            signals[arm] = signal
            base = acoustic_reference(arm)
            clock = signals[base]
            ref = case["reference", original_arm(arm)]
            f0 = signal["f0"]
            row = {k: clip[k] for k in (
                "key", "index", "voice", "text", "swap", "arm", "engine_speed", "control", "phonemes",
                "raw_samples", "trimmed_head", "samples", "pcm_sha256", "wall_ms", "cpu_ms", "native_peak", "gain",
            )}
            row.update(
                duration_ms=1000 * len(audio) / OUTPUT_RATE, rtf=clip["wall_ms"] * OUTPUT_RATE / (1000 * len(audio)),
                ms_from_fixed=1000 * (len(audio) - case["contour", "fixed"]["samples"]) / OUTPUT_RATE,
                reference_arm=ref["arm"], reference_cpu_ms=ref["cpu_ms"], reference_wall_ms=ref["wall_ms"],
                reference_pcm_sha256=ref["pcm_sha256"], reference_raw_samples=ref["raw_samples"],
                median_hz=float(np.median(f0[f0 > 0])) if (f0 > 0).any() else None,
                voiced_fraction=float((f0 > 0).mean()), embedding=signal["embedding"],
                **{k: signal[k] for k in ("strength", "rms_db", "peak", "peak_4x", "jump", "high_db", "clipped", "boundary")},
            )
            if arm == "fixed":
                row.update(negative_arm=negative["arm"], negative_pcm_sha256=negative["pcm_sha256"])
            for region, span in regions(signal).items():
                row[region + "_pitch_st"] = median_st(f0[span])
            if arm.startswith(("hold_", "both_")):
                row.update(
                    **matched(clock, signal), second_opening_st=matched(clock, signal, "causal")["opening_st"],
                    unmatched_peak_db=unmatched_peak(rendered[base], rendered[arm]),
                    trim_delta_ms=1000 * (len(audio) - ref["samples"]) / OUTPUT_RATE,
                    relative_cpu=clip["cpu_ms"] / case["contour", base]["cpu_ms"],
                    relative_wall=clip["wall_ms"] / case["contour", base]["wall_ms"],
                )
                for k in ("rms_db", "high_db", "jump", "strength", "boundary"):
                    row["delta_" + k] = signal[k] - clock[k] if None not in (signal[k], clock[k]) else None
            for model, transcribed in transcripts.items():
                decoded = transcribed[clip["pcm_sha256"]]
                values = recognize(clip["text"], decoded)
                row.update({model + "_" + k: v for k, v in values.items()})
            result.append(row)
    return result


def nearest_voices(data, enrollment):
    neutral = [r for r in enrollment if r["arm"] == "fixed"]
    voices = sorted({r["voice"] for r in neutral})
    models = {}
    for r in data:
        text = r["text"]
        if text not in models:
            training = [s for s in neutral if s["text"] != text]
            scale = np.maximum(1e-6, np.std([s["embedding"] for s in training], axis=0))
            centers = np.array([
                np.mean([s["embedding"] for s in training if s["voice"] == voice], axis=0) for voice in voices
            ])
            models[text] = scale, centers
        scale, centers = models[text]
        distances = np.linalg.norm((centers - r["embedding"]) / scale, axis=1)
        yield voices[distances.argmin()], scale


def compare_voices(data, enrollment):
    voices = sorted({r["voice"] for r in data})
    anchors = {(r["index"], r["voice"]): r["embedding"] for r in data if r["arm"] == "fixed"}
    for r, (nearest, scale) in zip(data, nearest_voices(data, enrollment), strict=True):
        matched_text = {}
        for voice in voices:
            anchor = anchors[r["index"], voice]
            matched_text[voice] = np.linalg.norm((r["embedding"] - anchor) / scale)
        r["nearest_neutral_voice"] = nearest
        r["same_text_voice"] = min(matched_text, key=matched_text.get)
        r["distance_ratio"] = float(matched_text.pop(r["voice"]) / min(matched_text.values()))


def offset_control(group, reference):
    words = sum(r["ctc_words"] for r in group)
    errors = sum(r["ctc_shifted_errors"] for r in group)
    return dict(
        words=words, errors=errors, wer=errors / words,
        same_transcript=sum(tokens(r["ctc_transcript"]) == tokens(r["ctc_shifted_transcript"]) for r in group),
        worse_at_both_offsets=sum(
            r["ctc_errors"] > reference[r["key"]]["ctc_errors"]
            and r["ctc_shifted_errors"] > reference[r["key"]]["ctc_shifted_errors"] for r in group
        ),
    )


def arm_summary(group, reference):
    summary = dict(
        renders=len(group), clipped=sum(r["clipped"] for r in group),
        applied=sum(r["control"] != 0 for r in group),
        overrange_4x=sum(r["peak_4x"] >= 1 for r in group),
        nearest_voice=sum(r["voice"] == r["nearest_neutral_voice"] for r in group),
        nearest_pooled=sum(r["voice"] == r["pooled_voice"] for r in group),
        retained_pooled=sum(r["pooled_voice"] == reference[r["key"]]["pooled_voice"] for r in group),
        retained_nearest=sum(
            r["nearest_neutral_voice"] == reference[r["key"]]["nearest_neutral_voice"] for r in group
        ),
        same_text_voice=sum(r["voice"] == r["same_text_voice"] for r in group),
    )
    for k in (
        "duration_ms", "ms_from_fixed", "wall_ms", "cpu_ms", "rtf", "median_hz", "rms_db", "distance_ratio", "gain",
        "peak", "peak_4x", "jump", "boundary", "strength", "opening_st", "middle_st", "end_st", "second_opening_st",
        "unmatched_peak_db", "trim_delta_ms", "relative_cpu", "relative_wall", "delta_rms_db", "delta_high_db",
        "delta_jump", "delta_strength", "delta_boundary", "voicing_flips", "lost_ms",
    ):
        if k in group[0]:
            summary[k] = describe(r[k] for r in group)
    if "joint_frames" in group[0]:
        summary["joint_frames"] = sum(r["joint_frames"] for r in group)
        summary["joint_over_six_st"] = sum(r["large_steps"] for r in group)
        sign = 1 if group[0]["arm"].endswith("_u") else -1
        summary["opening_direction"] = sum(sign * (r["opening_st"] or 0) > 0 for r in group)
    for model in ASR:
        words = sum(r[model + "_words"] for r in group)
        errors = sum(r[model + "_errors"] for r in group)
        normalized = sum(r[model + "_number_normalized_errors"] for r in group)
        delta = [r[model + "_errors"] - reference[r["key"]][model + "_errors"] for r in group]
        matches = sum(tokens(r[model + "_transcript"]) == tokens(reference[r["key"]][model + "_transcript"]) for r in group)
        summary[model] = dict(
            words=words, errors=errors, wer=errors / words, same_transcript=matches,
            number_normalized_errors=normalized, number_normalized_wer=normalized / words,
            worse=sum(d > 0 for d in delta), better=sum(d < 0 for d in delta),
        )
    if "ctc_shifted_transcript" in group[0]:
        summary["ctc_shifted"] = offset_control(group, reference)
    return summary


def contrasts(data):
    pairs = defaultdict(dict)
    for r in data:
        pairs[r["key"]][r["arm"]] = r
    results = {}
    for setting in ("speed", "hold", "both"):
        for region in ("opening", "end"):
            column = region + "_pitch_st"
            values, random_labels = [], []
            for pair in pairs.values():
                direct, gentle = pair[setting + "_u"], pair[setting + "_h"]
                if direct[column] is None or gentle[column] is None:
                    continue
                difference = direct[column] - gentle[column]
                values.append(difference)
                random_labels.append(-difference if direct["swap"] else difference)
            results[f"{setting}_{region}"] = {
                k: describe(delta) | {"positive": sum(d > 0 for d in delta)}
                for k, delta in (("paired", values), ("shuffled", random_labels))
            }
    return results


def shuffled_recognition(data):
    labels = defaultdict(list)
    for row in data:
        if row["arm"] == "fixed":
            continue
        group, direction = row["arm"].split("_")
        if row["swap"]:
            direction = {"h": "u", "u": "h"}[direction]
        labels[group + "_" + direction].append(row)
    results = {}
    for label, group in labels.items():
        results[label] = {}
        for model in ASR:
            words = sum(row[model + "_words"] for row in group)
            errors = sum(row[model + "_errors"] for row in group)
            results[label][model] = dict(words=words, errors=errors, wer=errors / words)
    return results


def paired_timing(cases, pauses, baseline="contour"):
    renders = [r for case in cases.values() for r in case.values()]
    holds = [
        dict(file=r["file"], backend=r["backend"], pause_ms=1000 * (end - start))
        for r in renders for start, end in pauses if r["started"] <= start <= end <= r["stopped"]
    ]
    report = dict(
        total_cpu_s=sum(r["cpu_ms"] for r in renders) / 1000,
        total_wall_s=sum(r["wall_ms"] for r in renders) / 1000,
        holds_included=holds,
    )
    for clock in ("cpu_ms", "wall_ms"):
        groups = defaultdict(list)
        differences = []
        elapsed, reference = 0, 0
        for case in cases.values():
            for direction in ("h", "u"):
                a, b = case["contour", "both_" + direction], case[baseline, "speed_" + direction]
                groups[a["text"]].append(a[clock] / b[clock])
                differences.append(a[clock] - b[clock])
                elapsed += a[clock]
                reference += b[clock]
        ratios = np.array(list(groups.values()))
        generator = np.random.default_rng(SEED)
        samples = generator.integers(len(groups), size=(5000, len(groups)))
        bootstrap = np.median(ratios[samples], axis=(1, 2))
        report[clock] = dict(
            paired_difference=describe(differences), paired_ratio=describe(ratios.ravel()),
            total_ratio=elapsed / reference,
            resampled_text_median_ratio_95=[round(float(v), 5) for v in np.percentile(bootstrap, (2.5, 97.5))],
        )
    return report


def aggregate(cases, data, pauses):
    by_arm = {arm: {r["key"]: r for r in data if r["arm"] == arm} for arm in ARMS}
    arms = {}
    for arm, group in by_arm.items():
        compared_to = acoustic_reference(arm)
        arms[arm] = dict(compared_to=compared_to, **arm_summary(list(group.values()), by_arm[compared_to]))
    timings = {}
    for arm in ARMS:
        reference = original_arm(arm)
        comparisons = [(case["contour", arm], case["reference", reference]) for case in cases.values()]
        timings[arm] = {"reference_arm": reference}
        for clock in ("cpu_ms", "wall_ms"):
            timings[arm][clock] = {
                "reference": describe(b[clock] for a, b in comparisons),
                "delta": describe(a[clock] - b[clock] for a, b in comparisons),
                "ratio": describe(a[clock] / b[clock] for a, b in comparisons),
            }
    return dict(
        blocks=len(cases), renders=sum(map(len, cases.values())), controls=controls(cases), arms=arms,
        direct_minus_gentle_st=contrasts(data), shuffled_recognition=shuffled_recognition(data),
        paired_against_original_graph=timings,
        directive_vs_same_graph_speed_only=paired_timing(cases, pauses),
        by_voice={
            voice: {arm: describe(r["opening_st"] for r in by_arm[arm].values() if r["voice"] == voice)
                    for arm in ("hold_h", "hold_u", "both_h", "both_u")} for voice in sorted({r["voice"] for r in data})
        },
    )


def listening_gain(clips):
    peak = max(
        max(np.abs(clip).max(), np.abs(soxr.resample(clip, OUTPUT_RATE, 16 * OUTPUT_RATE, quality="VHQ")).max())
        for clip in clips
    )
    return PEAK_LIMIT / max(PEAK_LIMIT, float(peak))


def listening(directory, cases, data):
    target = directory / "listen"
    target.mkdir(exist_ok=True)
    selected = [f"main-{i:02}-{voice}" for i, voice in enumerate(VOICES)]
    selected.append("main-11-af_heart")
    if "transfer-07-bm_george" in cases:
        selected.append("transfer-07-bm_george")
    if "audit-00-af_kore" in cases:
        selected.append("audit-00-af_kore")
    controls = {(row["key"], row["arm"]): row for row in data}

    def degradation(row):
        neutral = controls[row["key"], acoustic_reference(row["arm"])]
        errors = [row[model + "_errors"] - neutral[model + "_errors"] for model in ASR]
        return max(errors), sum(errors), row["distance_ratio"]

    active = [r for r in data if r["control"]]
    stress = {
        "recognition": max(active, key=degradation),
        "voice_distance": max(active, key=lambda r: r["distance_ratio"]),
        "lost_activity": max(active, key=lambda r: r["lost_ms"]),
        "headroom": min(active, key=lambda r: r["gain"]),
    }
    for risk in stress.values():
        if risk["key"] not in selected:
            selected.append(risk["key"])
    if "short-00-af_heart" in cases and "short-00-af_heart" not in selected:
        selected.append("short-00-af_heart")
    ordering = {}
    rng = random.Random(SEED)
    for key in selected:
        case = cases[key]
        for label, arms in (
            ("fixed-speed", ["fixed", "hold_h", "hold_u"]),
            ("speed-only", ["fixed", "speed_h", "speed_u"]),
            ("directive", ["fixed", "both_h", "both_u"]),
        ):
            rng.shuffle(arms)
            name = f"{key}-{label}.wav"
            clips = [waveform(directory, case["contour", arm]) for arm in arms]
            gain = listening_gain(clips)
            pause = np.zeros(round(0.4 * OUTPUT_RATE), dtype=np.float32)
            audio = np.concatenate((clips[0], pause, clips[1], pause, clips[2]))
            sf.write(target / name, gain * audio, OUTPUT_RATE, subtype="PCM_16")
            check, sr = sf.read(target / name, dtype="float32")
            if sr != OUTPUT_RATE or check.shape != audio.shape or np.max(np.abs(check - gain * audio)) > 1 / 32768:
                raise ValueError(f"Listening clip does not match the recorded renders: {name}")
            ordering[name] = dict(order=arms, gain=gain, text=case["contour", "fixed"]["text"])
    (target / "key.json").write_text(json.dumps(ordering, indent=2) + "\n")
    return dict(
        selection=selected, stress_cases={name: [row["key"], row["arm"]] for name, row in stress.items()}, seed=SEED,
    )


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, float):
        return round(value, 6)
    return value


def summarize(directory, output, splits, guard_log=None):
    models = (*ASR, "ctc_shifted") if (directory / "ctc_shifted.jsonl").is_file() else ASR
    asr = {m: {r["pcm_sha256"]: r["transcript"] for r in rows(directory / f"{m}.jsonl")} for m in models}
    if guard_log is not None and not guard_log.is_file():
        raise ValueError(f"Missing process guard log {guard_log}")
    pauses = [p for run in rows(guard_log) for p in run.get("pauses", []) if len(p) == 2] if guard_log else []
    config = {b: json.loads((directory / b / "config.json").read_text()) for b in BACKENDS}
    for k in ("seed", "cpu_threads", "sample_rate", "voices_sha256", "versions"):
        if config["reference"][k] != config["contour"][k]:
            raise ValueError(f"Different runtime settings for {k}")
    report = {
        "backends": config, "sources": SOURCES,
        "voices": {s: SPEAKERS[s] for s in splits}, "texts": {s: TEXTS[s] for s in splits},
        "envelope": dict(
            min_phonemes=MIN_PHONEMES, full_phonemes=FULL_PHONEMES, above_hz=MIN_PITCH_HZ,
            linear_profile=PROFILE, peak_limit=PEAK_LIMIT, peak_oversampling=PEAK_OVERSAMPLE,
        ),
        "recognizers": {m: json.loads((directory / f"{m}.json").read_text()) for m in models},
        "shuffle_seed": SEED, "grouping": "one balanced within-pair label permutation per text and voice",
        "scope": "warm single-phrase synthesis", "human_ratings": 0, "checked_pauses": guard_log is not None,
        "arm_key": {"h": "hesitation cue", "u": "urgency cue", "hold": "contour with speed fixed at one",
                    "speed": "speed only", "both": "contour and calibrated speed", "fixed": "no directive"},
        "signal": {"pitch_hz": [60, 500], "window_ms": 40, "hop_ms": 10, "periodicity_floor": 0.55,
                   "regions": "thirds of active span", "speaker_proxy": "neutral MFCC centroid excluding query text",
                   "pooled_enrollment": [s for s in splits if s != "short"]},
    }
    all_rows, all_cases = [], {}
    for split in splits:
        cases = validated(directory, split)
        data = measurements(directory, cases, asr)
        all_rows.extend(data)
        all_cases.update(cases)
    enrollment = [r for r in all_rows if not r["key"].startswith("short-")]
    for row, (nearest, _) in zip(all_rows, nearest_voices(all_rows, enrollment), strict=True):
        row["pooled_voice"] = nearest
    grouped = {s: [r for r in all_rows if r["key"].startswith(s + "-")] for s in splits}
    for split, data in grouped.items():
        cases = {name: case for name, case in all_cases.items() if name.startswith(split + "-")}
        compare_voices(data, grouped["main"] if split == "short" else data)
        report[split] = aggregate(cases, data, pauses)
    report["pooled"] = dict(
        blocks=len(all_cases), renders=sum(map(len, all_cases.values())), controls=controls(all_cases),
        distinct_pcm=len({r["pcm_sha256"] for case in all_cases.values() for r in case.values()}),
        direct_minus_gentle_st=contrasts(all_rows),
        excluding_short_probes_st=contrasts(enrollment),
        directive_vs_same_graph_speed_only=paired_timing(all_cases, pauses),
        directive_vs_original_speed_only=paired_timing(all_cases, pauses, baseline="reference"),
    )
    report["listening"] = listening(directory, all_cases, all_rows)
    peaks = json.loads((directory / "peaks.json").read_text())
    if peaks.pop("config") != config["contour"]:
        raise ValueError("The peak audit used a different renderer")
    report["peaks"] = peaks
    stream = directory / "stream"
    if stream.exists():
        report["streaming"] = {}
        for source in ("replay", "misses"):
            settings = json.loads((stream / f"{source}-config.json").read_text())
            if (
                settings["graph"] != config["contour"]["manifest"]["graph_sha256"]
                or settings["contour_runtime_sha256"] != config["contour"]["contour_runtime_sha256"]
            ):
                raise ValueError("The replay and matched renders used different models")
            records = rows(stream / f"{source}.jsonl")
            result = json.loads((stream / f"{source}-summary.json").read_text())
            if len(records) != result["preview"]["pairs"] * len(settings["arms"]):
                raise ValueError("Incomplete streaming benchmark")
            result["config"] = settings
            result["observations"] = [
                {k: r[k] for k in (
                    "id", "round", "speed", "arm", "first_ms", "first_confirmed_ms", "onset_ms",
                    "cpu_ms", "gap_ms", "max_replay_lag_ms", "cancel_ms",
                )} | {"pcm_sha256": [p["pcm_sha256"] for p in r["phrases"]]}
                for r in records
            ]
            result["holds_included"] = [
                dict(file=r["file"], pause_ms=1000 * (end - start))
                for r in records for start, end in pauses if r["started"] <= start <= end <= r["stopped"]
            ]
            report["streaming"][source] = result
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = dict.fromkeys(k for r in all_rows for k in r if k != "embedding")
    with output.with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rounded(r) for r in sorted(all_rows, key=lambda r: (r["key"], r["arm"])))
    output.with_suffix(".json").write_text(json.dumps(rounded(report), indent=2, allow_nan=False) + "\n")
    print(output, len(all_rows), report["main"]["controls"])


def main():
    parser = argparse.ArgumentParser(description="Audit matched Kokoro waveforms and prepare blind listening clips")
    parser.add_argument("--directory", type=Path, default=DESTINATION)
    parser.add_argument("--output", type=Path, default=Path("experiments/synthesis/contour"))
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--guard-log", type=Path, help="Optional JSONL with monotonic process pause intervals")
    args = parser.parse_args()
    summarize(args.directory, args.output, ("main",) if args.main_only else tuple(TEXTS), args.guard_log)


if __name__ == "__main__":
    main()
