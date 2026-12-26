from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import asdict

import numpy as np

from synthesis_focus_native_run import clip
from synthesis_focus_native_study import (
    CALLS, CHOICE, OPTIONS, REGISTERED, RESULTS, SEED, arms, digest, plan, write_json,
)
from synthesis_focus_render import RATE, read, waveform
from synthesis_focus_score import (
    alignment, cluster_rate, detector_stats, read_scores, recognition_stats, signal_features, stats,
    transcription, word_features,
)


def difference(current, reference):
    if current is None or reference is None:
        return None
    return current - reference


def native_values(audio, words):
    values = []
    for word in words:
        segment = audio[word["start"]:word["end"]]
        features = word_features(segment)
        values.append(dict(pitch=features["f0_median_st"], rms=features["rms_db"], ms=len(segment) / 24))
    return values


def drift(before, current, target, other):
    if not before or not current:
        return {}
    result = {}
    for measure in ("pitch", "rms", "ms"):
        deltas = [difference(b[measure], a[measure]) for a, b in zip(before, current, strict=True)]
        result["target_" + measure] = deltas[target]
        result["sibling_" + measure] = deltas[other]
        rest = [abs(v) for i, v in enumerate(deltas) if i != target and v is not None]
        result["rest_mean_abs_" + measure] = float(np.mean(rest)) if rest else None
    return result


def acoustics(folder, row, arm):
    item = clip(folder, row, arm)
    audio = waveform(folder, item)
    if item["words"] and [w["text"] for w in item["words"]] != row["words"]:
        raise ValueError("Inconsistent word order")
    return item, audio, native_values(audio, item["words"])


def qualified(item, rule):
    pitch = rule["target_median_pitch_delta_st"]
    level = rule["target_rms_delta_db"]
    required = ("target_pitch", "target_rms", "sibling_pitch", "sibling_rms")
    return (
        item["status"] == "native" and all(item.get(key) is not None for key in required)
        and pitch[0] <= item["target_pitch"] <= pitch[1] and level[0] <= item["target_rms"] <= level[1]
        and abs(item["sibling_pitch"]) <= rule["sibling_max_absolute_median_pitch_st"]
        and abs(item["sibling_rms"]) <= rule["sibling_max_absolute_rms_db"]
    )


def choose(trials, rule):
    passes = {k: sum(qualified(item, rule) for item in values) for k, values in trials.items()}
    candidates = [k for k in trials if not any(item["new_overrange"] for item in trials[k])]
    if not candidates:
        raise ValueError("No native control passed the peak check")
    result = min(candidates, key=lambda k: (-passes[k], OPTIONS[k].frames, OPTIONS[k].energy_db, OPTIONS[k].semitones))
    return result, passes


def select(folder, signature):
    rule = read(REGISTERED)["design"]["development"]
    cases = plan("development")
    trials = {k: [] for k in OPTIONS}
    for row in cases:
        baseline = clip(folder, row, "neutral")
        reference = signal_features(waveform(folder, baseline))["peak_8x"]
        for side, other in (("a", "b"), ("b", "a")):
            sham, _, base_values = acoustics(folder, row, "sham_" + side)
            if sham["pcm_sha256"] != baseline["pcm_sha256"]:
                raise ValueError("Native graph changed an unmodified control")
            for kind in OPTIONS:
                treatment, wave, values = acoustics(folder, row, kind + "_" + side)
                peak = signal_features(wave)["peak_8x"]
                trials[kind].append(dict(
                    pair=row["pair"], side=side, status=treatment["status"], new_overrange=reference < 1 <= peak,
                    **drift(base_values, values, row["targets"][side], row["targets"][other]),
                ))
    choice, passes = choose(trials, rule)
    write_json(folder / "development_values.json", trials)
    summaries = {k: dict(
        statuses=dict(Counter(r["status"] for r in rows)),
        new_overrange=sum(r["new_overrange"] for r in rows),
        **{measure: stats(r.get(measure) for r in rows) for measure in (
            "target_pitch", "target_rms", "target_ms", "sibling_pitch", "sibling_rms",
        )},
    ) for k, rows in trials.items()}
    return dict(
        protocol=signature, selected=choice, shape=asdict(OPTIONS[choice]), eligible_requests=passes,
        pairs=len(cases), requests_per_option=2 * len(cases), exact_neutral_shams=2 * len(cases),
        development_signals=digest(folder / "signals.json"), values=digest(folder / "development_values.json"),
        candidates=summaries, v6_used=False, asr_used=False,
    )


def measured_pitch(audio, transcript, row, spec):
    import parselmouth

    words = transcript["words"]
    positions = alignment(row["words"], words)
    low, high = spec["pitch_hz"]
    pitch = parselmouth.Sound(audio, sampling_frequency=RATE).to_pitch_ac(
        time_step=spec["step_s"], pitch_floor=low, pitch_ceiling=high,
    )
    centers = pitch.xs()
    f0 = pitch.selected_array["frequency"]
    values = {"a": None, "b": None}
    for side, index in row["targets"].items():
        if index in positions:
            word = words[positions[index]]
            voiced = f0[(centers >= word["start"]) & (centers < word["end"]) & (f0 > 0)]
            if len(voiced) >= spec["voiced_frames_minimum"]:
                values[side] = float(12 * np.log2(np.quantile(voiced, spec["quantile"])))
    return values


def observe(folder, row, spec):
    entries = {}
    native_clock = {}
    for arm in arms("held"):
        record, audio, native_clock[arm] = acoustics(folder, row, arm)
        heard = read_scores(folder, "asr", record["pcm_sha256"])
        asr = transcription(folder, row, record, True)
        signal = signal_features(audio)
        if signal["onset_ms"] != record["onset_ms"]:
            raise ValueError("Unexpected shift in audible onset")
        entries[arm] = dict(
            **{key: record[key] for key in (
                "id", "pcm_sha256", "samples", "status", "latency", "attenuation_db", "calls", "frames",
            )},
            **signal, clock_pitch=measured_pitch(audio, heard, row, spec), asr=asr, drift={},
        )
    reference = entries["neutral"]["pcm_sha256"]
    for side, other in (("a", "b"), ("b", "a")):
        sham = "sham_" + side
        if entries[sham]["pcm_sha256"] != reference:
            continue
        for kind in CALLS:
            arm = kind + "_" + side
            entries[arm]["drift"] = drift(
                native_clock[sham], native_clock[arm], row["targets"][side], row["targets"][other],
            )
    return dict(
        **{k: row[k] for k in ("pair", "id", "suite", "voice", "speed")},
        variants=entries,
    )


def paired_values(record, mode, metric):
    a, b = [record["variants"][mode + "_" + s] for s in "ab"]
    x, y = (a["asr"]["scores"], b["asr"]["scores"]) if metric == "v6" else (a["clock_pitch"], b["clock_pitch"])
    return difference(x["a"], y["a"]), difference(y["b"], x["b"])


def win(record, mode):
    d = paired_values(record, mode, "v6")
    return int(None not in d and sum(d) > 0)


def joint(records, mode, key, minimum):
    values = [(r["id"], paired_values(r, mode, key)) for r in records]
    complete = [d for _, d in values if None not in d]
    passes = [(name, int(None not in d and min(d) >= minimum)) for name, d in values]
    return dict(
        both=cluster_rate(passes), covered_pairs=len(complete), both_count=sum(v for _, v in passes),
        each_delta=stats(v for _, d in values for v in d),
        reversed_positive=sum(sum(d) < 0 for d in complete),
    )


def clustered_median(values):
    grouped = defaultdict(list)
    for name, value in values:
        grouped[name].append(value)
    samples = np.asarray(list(grouped.values()), dtype=float)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(grouped), size=(5000, len(grouped)))
    medians = np.median(samples[draws].reshape(5000, -1), axis=1)
    return np.percentile(medians, [2.5, 97.5]).round(4).tolist()


def latency_diff(records, mode, reference):
    changes = []
    for row in records:
        v = row["variants"]
        for side in "ab":
            actual = v[mode + "_" + side]
            base = v["neutral" if reference == "neutral" else reference + "_" + side]
            delta = {clock: actual["latency"][clock] - base["latency"][clock] for clock in ("wall_ms", "cpu_ms")}
            changes.append(delta | dict(
                audible_ms=delta["wall_ms"] + actual["onset_ms"] - base["onset_ms"],
            ))
    return {
        key: stats(r[key] for r in changes) | dict(median_ci95=clustered_median([
            (records[i // 2]["id"], r[key]) for i, r in enumerate(changes)
        ])) for key in changes[0]
    }


def summarize(records, mode, spec):
    pairs = [
        (r["variants"]["neutral"], r["variants"][mode + "_" + s], s) for r in records for s in "ab"
    ]
    edits = [b for _, b, _ in pairs]
    drift_keys = [part + "_" + measure for part in ("target", "sibling", "rest_mean_abs") for measure in ("pitch", "rms", "ms")]
    return dict(
        pairs=len(records), requests=len(edits), mapped=sum(bool(e["drift"]) for e in edits),
        both_mapped=sum(all(r["variants"][mode + "_" + s]["drift"] for s in "ab") for r in records),
        status=dict(Counter(e["status"] for e in edits)),
        equal_neutral=sum(a["pcm_sha256"] == b["pcm_sha256"] for a, b, _ in pairs),
        new_overrange=sum(a["peak_8x"] < 1 <= b["peak_8x"] for a, b, _ in pairs),
        overrange=sum(e["peak_8x"] >= 1 for e in edits), max_peak_8x=max(e["peak_8x"] for e in edits),
        attenuated=sum(e["attenuation_db"] > 0 for e in edits),
        max_attenuation_db=max(e["attenuation_db"] for e in edits),
        v6=detector_stats(records, mode), v6_both=joint(records, mode, "v6", 1),
        pitch=joint(records, mode, "pitch", spec["both_delta_st_ge"]),
        recognition=recognition_stats(pairs),
        drift={key: stats(e["drift"].get(key) for e in edits) for key in drift_keys},
        length_change_ms=stats((b["samples"] - a["samples"]) / 24 for a, b, _ in pairs),
        latency=dict(
            wall_ms=stats(e["latency"]["wall_ms"] for e in edits),
            cpu_ms=stats(e["latency"]["cpu_ms"] for e in edits),
            audible_ms=stats(e["latency"]["wall_ms"] + e["onset_ms"] for e in edits),
        ),
    )


def evidence(records, path):
    with path.open("w", newline="") as stream:
        writer = None
        for draw, row in enumerate(records, 1):
            for arm, e in row["variants"].items():
                a = e["asr"]
                item = dict(
                    draw=draw, pair=row["pair"], voice=row["voice"], speed=row["speed"], arm=arm,
                    **{k: e[k] for k in (
                        "id", "pcm_sha256", "status", "samples", "calls", "frames", "attenuation_db",
                        "peak", "peak_8x", "onset_ms",
                    )},
                    **e["latency"], words=a["words"], errors=a["errors"],
                    matched_a=a["matched"]["a"], matched_b=a["matched"]["b"],
                    v6_a=a["scores"]["a"], v6_b=a["scores"]["b"],
                    praat_a_st=e["clock_pitch"]["a"], praat_b_st=e["clock_pitch"]["b"],
                    **{part + "_" + k: e["drift"].get(part + "_" + k)
                       for part in ("target", "sibling", "rest_mean_abs") for k in ("pitch", "rms", "ms")},
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=item, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(item)


def score(folder, context):
    design = read(REGISTERED)["design"]
    spec = design["secondary"]
    records = [observe(folder, r, spec) for r in plan("held")]
    results = {mode: summarize(records, mode, spec) for mode in CALLS}
    primary = results["native"]
    advantage = {mode: cluster_rate([
        (r["id"], win(r, "native") - win(r, mode)) for r in records
    ]) for mode in ("level", "prior")}
    deltas = {base: latency_diff(records, "native", base) for base in design["latency"]["comparisons"]}
    sham = results["sham"]
    checks = design["follow_up"]
    summary = dict(
        exact_shams=sham["equal_neutral"] == 2 * len(records),
        mapped=primary["both_mapped"] / primary["pairs"] >= checks["minimum_mapped"],
        strict_v6=primary["v6"]["strict_rate"]["ci95"][0] > checks["minimum_strict_v6_lower_ci_exclusive"],
        beats_level=advantage["level"]["ci95"][0] > checks["minimum_paired_advantage_over_intensity_lower_ci_exclusive"],
        pitch=primary["pitch"]["both"]["ci95"][0] > checks["minimum_dual_pitch_lower_ci_exclusive"],
        intelligibility=primary["recognition"]["delta_wer"] <= checks["maximum_added_wer"],
        peaks=primary["new_overrange"] <= checks["new_8x_overrange"],
        overhead=deltas["prior"]["wall_ms"]["p50"] < checks["median_wall_delta_prior_lt_ms"],
    )
    groups = {}
    for key in ("voice", "suite"):
        for name in sorted({r[key] for r in records}):
            subset = [r for r in records if r[key] == name]
            groups[name] = {k: detector_stats(subset, k)["counts"] for k in CALLS}
    raw = [r["variants"]["neutral"] for r in records]
    write_json(folder / "measurements.json", records)
    table = RESULTS / "focus_native.csv"
    evidence(records, table)
    result = dict(
        settings=context, selected=read(CHOICE)["selected"], checks=summary, results=results,
        paired_v6_advantage=advantage, paired_native_minus_ms=deltas, v6_by_group=groups,
        original=dict(
            wall_ms=stats(e["latency"]["wall_ms"] for e in raw), cpu_ms=stats(e["latency"]["cpu_ms"] for e in raw),
            audible_ms=stats(e["latency"]["wall_ms"] + e["onset_ms"] for e in raw),
            overrange=sum(e["peak_8x"] >= 1 for e in raw),
        ),
        signals=digest(folder / "signals.json"), rows=digest(table), listeners=False, hardware=False,
    )
    write_json(RESULTS / "focus_native.json", result)
    return result
