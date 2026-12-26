from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import soundfile as sf

from build_synthesis_stream import OUT
from adaptive_s2s.textutil import tokens
from check_synthesis_contour import NUMBER_WORDS
from evaluate_synthesis_stream import CALLBACK, milliseconds, positioned, summarize_arm
from inkling_duplex.synthesis_head import eligible_opening, trim_leading_quiet
from spoken_reasoning import ROOT, digest, write_json
from synthesis_schedule import PROTOCOL, anchor, percentiles
from synthesis_windows import RATE

DESTINATION = ROOT / "experiments/synthesis/stream_results.json"
PACING = DESTINATION.with_name("pacing_protocol.json")
SERIES = ("probe4", "development4", "paceddev4", "pacedheld4", "pacedreference4", "pacedslow4", "paceddiagnostic4")
METRICS = (
    "ready_ms", "onset_ms", "content_phrase_ms", "content_word_ms", "final_ms", "last_ready_ms", "max_gap_ms",
    "longest_quiet_ms", "cpu_ms", "lag_ms",
)
GAPS = ("gap_turns_gt_0", "gap_turns_gt_80", "gap_turns_gt_250", "gap_turns_gt_500", "internal_underruns", "gap_total_ms")


def read(path):
    return json.loads(path.read_text())


def checked_pcm(path, record):
    path = path.with_suffix(".wav")
    data, rate = sf.read(path, dtype="float32")
    if (
        rate != RATE or data.ndim != 1 or len(data) != sum(b["samples"] for b in record["blocks"])
        or record["pcm_sha256"] != digest(path)
    ):
        raise ValueError(f"Corrupt audio {path}")
    return data


def paired(before, after, metric):
    groups = defaultdict(list)
    for left, right in zip(before, after, strict=True):
        if (left["id"], left["group"]) != (right["id"], right["group"]):
            raise ValueError("Unpaired turns")
        a, b = left["metrics"][metric], right["metrics"][metric]
        if a is not None and b is not None:
            groups[left["group"]].append(b - a)
    if not groups:
        return None
    values = [v for array in groups.values() for v in array]
    sums = np.array([sum(a) for a in groups.values()])
    counts = np.array([len(a) for a in groups.values()])
    indices = np.random.default_rng(539).integers(0, len(groups), size=(5000, len(groups)))
    boot = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {
        **percentiles(values), "groups": len(groups), "mean": round(sum(values) / len(values), 3),
        "mean_ci95": np.percentile(boot, [2.5, 97.5]).round(3).tolist(),
        "earlier": sum(v < -0.01 for v in values), "later": sum(v > 0.01 for v in values),
    }


def error_sensitivity(reference, candidates):
    deltas = [
        right["asr"]["number_normalized_errors"] - left["asr"]["number_normalized_errors"]
        for left, right in zip(reference, candidates, strict=True)
    ]
    left_out = [sum(deltas) - delta for delta in deltas]
    return dict(
        fewer_error_turns=sum(delta < 0 for delta in deltas),
        max_single_turn_change=max(abs(delta) for delta in deltas),
        leave_one_out_error_delta=[min(left_out), max(left_out)],
    )


def common_clock(folder, arm):
    measures = []
    for path in sorted((folder / "full").glob("*.json")):
        current = read(folder / "current" / path.name)
        whole = read(path)
        partial = read(folder / arm / path.name)
        a = checked_pcm(path, whole)
        if not np.array_equal(a, checked_pcm(folder / "current" / path.name, current)):
            raise ValueError("Cannot transfer the measured model durations to a different unwindowed render")
        before = whole["renders"][0]["events"][0]
        after = partial["renders"][0]["events"][0]
        if any(before[k] != after[k] for k in ("durations", "speed", "frames", "tokens")):
            raise ValueError("The acoustic sequence or speed changed across window arms")
        b = checked_pcm(folder / arm / path.name, partial)
        a_start = before["trim_head"]
        b_start = after["lead_head"] if len(partial["blocks"]) > 1 else after["trim_head"]
        left, right = max(a_start, b_start), min(before["trim_end"], after["trim_end"])
        x = a[left - a_start:right - a_start].astype(float)
        y = b[left - b_start:right - b_start].astype(float)
        if not len(x) == len(y) == right - left:
            raise ValueError("Missing first-sentence audio")
        snr = 10 * np.log10(np.mean(x ** 2) / max(1e-16, np.mean((y - x) ** 2)))
        measures.append(float(snr))
    return percentiles(measures)


def collect_arms(folder, settings, by_arm, details):
    if settings["protocol"] != digest(PROTOCOL):
        raise ValueError("Experiment protocol changed")
    reference = settings["arms"][0]
    base = by_arm[reference]
    rows = [r for r in details if r["arm"] == reference]
    summary = {}
    for arm, data in by_arm.items():
        candidates = [r for r in details if r["arm"] == arm]
        measured = data["timing"]
        quality = data["quality"]
        asr = data["asr"]
        if len(candidates) != data["n"] or asr["words"] != base["asr"]["words"]:
            raise ValueError("Incomplete ASR or timing records")
        statistics = {
            "n": data["n"], "timing_ms": {
                key.removesuffix("_ms"): [measured[key]["p50"], measured[key]["p95"]] for key in METRICS
            },
            "gaps": {key: measured[key] for key in GAPS},
            "quality": {k: v for k, v in quality.items() if k not in ("peak4", "joint")},
            "asr": dict(
                **asr, aligned=measured["content_word_ms"]["n"],
                **error_sensitivity(rows, candidates),
                word_error_pct=round(100 * asr["number_normalized_errors"] / asr["words"], 3),
            ),
        }
        if folder.name == "probe4" and arm not in {"current", "full"}:
            statistics["quality"]["first_sentence_snr_db_on_model_clock"] = common_clock(folder, arm)
        if arm != reference:
            statistics["paired_ms"] = {name.removesuffix("_ms"): paired(rows, candidates, name) for name in (
                "onset_ms", "content_phrase_ms", "content_word_ms", "final_ms", "max_gap_ms", "cpu_ms",
            )}
            statistics["failures"] = [key for key, failed in {
                "drift": quality["max_duration_delta_ms"] > 45,
                "level": quality["peak4_overrange"] > base["quality"]["peak4_overrange"],
                "asr": asr["number_normalized_errors"] - base["asr"]["number_normalized_errors"] > asr["words"] * 0.005,
                "gap": measured["gap_turns_gt_80"] > base["timing"]["gap_turns_gt_80"],
                "pcm": "observer" in settings and quality["retained_exact"] < data["n"],
            }.items() if failed]
        summary[arm] = statistics
    return summary


def select_opening(folder, base, candidate):
    name = base["id"] + ".json"
    original = read(folder / "current" / name)
    signal = checked_pcm(folder / "current" / name, original)
    opening = original["schedule"][0]["text"]
    eligible = eligible_opening(opening)
    size = original["blocks"][0]["samples"]
    removed = size - len(trim_leading_quiet(opening, signal[:size]))
    selected = candidate if eligible else base
    if base["id"] != candidate["id"] or original["id"] != base["id"]:
        raise ValueError("Mismatched trial pair")
    if eligible:
        alternate = read(folder / "trim" / name)
        if (
            original["schedule"] != alternate["schedule"] or original["speed"] != alternate["speed"]
            or [b["samples"] for b in alternate["blocks"]] != [size - removed] + [
                b["samples"] for b in original["blocks"][1:]
            ]
            or not np.array_equal(signal[removed:], checked_pcm(folder / "trim" / name, alternate))
            or anchor(original["text"]) >= len(opening.split())
        ):
            raise ValueError(f"Measured trim differs from the opening-only policy on {name}")
    elif removed:
        raise ValueError("Acknowledgement was trimmed")
    return selected | {"arm": "opening_only"}, (original, eligible, removed)


def callback_sensitivity(decisions):
    counts = []
    for phase in range(0, CALLBACK, RATE // 1000):
        gaps = []
        for record, _, removed in decisions:
            first, *tail = record["blocks"]
            trimmed = record | {"blocks": [first | {"samples": first["samples"] - removed}, *tail]}
            gaps.append([
                milliseconds(max(b["gap"] for b in positioned(take, phase=phase)))
                for take in (record, trimmed)
            ])
        counts.append({
            "baseline": sum(a > 80 for a, b in gaps), "opening_only": sum(b > 80 for a, b in gaps),
            "new": sum(a <= 80 < b for a, b in gaps), "max_added_ms": round(max(b - a for a, b in gaps), 3),
        })
    return {
        "offsets": len(counts), "offset_step_ms": 1,
        **{key: [min(c[key] for c in counts), max(c[key] for c in counts)] for key in counts[0]},
    }


def critical_path(baseline, decisions):
    phases = defaultdict(list)
    for row, (record, _, _) in zip(baseline, decisions, strict=True):
        metrics = row["metrics"]
        if metrics["content_word_ms"] is None:
            continue
        start = record["schedule"][0]["preview_s"] * 1000
        phases["request_to_first_renderable"].append(start)
        phases["first_renderable_to_ready"].append(metrics["ready_ms"] - start)
        phases["ready_to_first_audible"].append(metrics["onset_ms"] - metrics["ready_ms"])
        phases["first_audible_to_aligned_content"].append(metrics["content_word_ms"] - metrics["onset_ms"])
        phases["request_to_aligned_content"].append(metrics["content_word_ms"])
    return {name: percentiles(v) | {"mean": round(sum(v) / len(v), 3)} for name, v in phases.items()}


def asr_regressions(baseline, selected, decisions):
    def normalized(text):
        return [NUMBER_WORDS.get(w, w) for w in tokens(text)]

    regressions = []
    for before, after, (record, _, _) in zip(baseline, selected, decisions, strict=True):
        delta = after["asr"]["number_normalized_errors"] - before["asr"]["number_normalized_errors"]
        if delta > 0:
            target = normalized(record["text"])
            transcript = normalized(after["asr"]["transcript"])
            regressions.append(dict(
                id=before["id"], extra_errors=delta, full_target_then_insertions=transcript[:len(target)] == target,
            ))
    return regressions


def opening_estimate(folder, settings, details):
    baseline = [r for r in details if r["arm"] == "current"]
    trials = [r for r in details if r["arm"] == "trim"]
    selected, decisions = zip(*(
        select_opening(folder, a, b) for a, b in zip(baseline, trials, strict=True)
    ))
    arms = {
        "current": summarize_arm(baseline, baseline, acoustic=True, asr=True),
        "opening_only": summarize_arm(selected, baseline, acoustic=True, asr=True),
    }
    removed = [milliseconds(n) for _, _, n in decisions]
    comparison = collect_arms(folder, settings, arms, [*baseline, *selected])
    return dict(
        eligibility="first_committed_text_only", eligible=sum(e for _, e, _ in decisions),
        adjusted=sum(n > 0 for n in removed),
        skipped_ms=percentiles(removed) | {"mean": round(sum(removed) / len(removed), 3)},
        fixed_current_release_gap_sensitivity=callback_sensitivity(decisions),
        baseline_critical_path_ms=critical_path(baseline, decisions),
        asr_regressions=asr_regressions(baseline, selected, decisions),
        opening_only=comparison["opening_only"],
    )


def collect(folder, hold_ms=0, suite="all"):
    tag = f"{hold_ms}-0-asr"
    result = read(folder / f"result-{tag}.json")
    details = read(folder / f"details-{tag}.json")
    settings = result["settings"]
    if result.get("hold_ms") != hold_ms or result.get("phase") != 0:
        raise ValueError("Unexpected callback or hold")
    if suite != "all":
        details = [r for r in details if r["suite"] == suite]
    if "observer" in settings:
        protocol = read(PACING)
        planned = protocol["design"]["schedule"][settings["panel"]].split()
        if (
            settings["observer"] != protocol["source_sha256"] or settings["arms"] != planned
            or protocol["prior_sha256"] != settings["protocol"]
        ):
            raise ValueError("Pacing run differs from the registered experiment")
        baseline = [row for row in details if row["arm"] == planned[0]]
        for arm in planned:
            sample = [row for row in details if row["arm"] == arm]
            if summarize_arm(sample, baseline, acoustic=True, asr=True) != result["summaries"][suite][arm]:
                raise ValueError("The recorded trials do not reproduce their aggregate")
    measured = collect_arms(folder, settings, result["summaries"][suite], details)
    report = dict(config=settings, hold_ms=hold_ms, suite=suite, arms=measured)
    if "trim" in settings["arms"]:
        report["post_hoc_opening_only_estimate"] = opening_estimate(folder, settings, details)
    return report


def isolate_hold(folder):
    records = [read(path) for path in sorted((folder / "current").glob("*.json"))]
    expected = read(folder / "result-0-0-asr.json")["summaries"]["all"]["current"]["n"]
    if len(records) != expected:
        raise ValueError("Missing a baseline trial for the pacing analysis")
    results = {}
    for hold in (0, 64, 128, 192):
        gaps, delays = [], []
        for record in records:
            before = next(positioned(record))["start"]
            timing = list(positioned(record, hold))
            gaps.append(milliseconds(sum(b["gap"] for b in timing)))
            delays.append(milliseconds(timing[0]["start"] - before))
        results[str(hold)] = dict(
            turns=len(records), gap_total_ms=round(sum(gaps), 3), extra_opening_delay_ms=percentiles(delays),
            turns_total_gap_gt_80=sum(v > 80 for v in gaps), turns_total_gap_gt_250=sum(v > 250 for v in gaps),
        )
    return results


def build():
    studies = {name: collect(OUT / name) for name in SERIES}
    for suite in ("phase5", "v5_direct"):
        studies[f"pacedreference4_{suite}"] = collect(OUT / "pacedreference4", suite=suite)
    for hold in (64, 128, 192):
        studies[f"pacedslow4_{hold}"] = collect(OUT / "pacedslow4", hold)
    guards = [json.loads(line) for line in (OUT / "guard.jsonl").read_text().splitlines()]
    report = {
        "timing_order": ["p50", "p95"], "delta": "candidate_minus_current", "bootstrap": {
            "unit": "scenario_group", "statistic": "paired_mean", "seed": 539, "samples": 5000,
        },
        "timing": {
            "clock": "recorded_decoder_token_replay_plus_warm_cpu_render_until_ready",
            "onset": "software_player_32ms_callback_then_speech_mask",
            "content_word": "later_of_aligned_first_non_generic_word_and_its_phrase_onset",
            "excluded": ["endpoint", "input_asr", "live_capture_queue_poll", "speaker_device", "listener_judgment"],
            "reference_clock_starts_at": "text_available",
        },
        "slow_baseline_only_simulated_hold_ms": isolate_hold(OUT / "pacedslow4"),
        "post_hoc_opening_only_estimate": {
            "policy": digest(ROOT / "src/inkling_duplex/synthesis_head.py"),
            "design": "select_whole_measured_trim_trial_if_eligible_else_current_confirm_pcm_identity",
            "fresh_runtime_measurement": False, "includes_device_output": False,
            "gap_sensitivity": "replay_shorter_first_block_at_unchanged_baseline_release_times",
        },
        "guards": {
            "maximum_rss_mib": max(r["maxrss_mib"] for r in guards),
            "pauses": sum(r["pauses"] for r in guards), "unsuccessful": [r["stage"] for r in guards if r["status"]],
        },
        "pacing_protocol_sha256": digest(PACING), "runs": studies,
    }
    write_json(DESTINATION, report)
    print(DESTINATION, digest(DESTINATION))


if __name__ == "__main__":
    build()
