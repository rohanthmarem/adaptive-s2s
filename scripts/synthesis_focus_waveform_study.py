from __future__ import annotations

import argparse
import csv
import io
import json
import os
from collections import Counter
from importlib.metadata import version

import parselmouth

from synthesis_focus_native_run import clip
from synthesis_focus_native_study import (
    CHOICE, REGISTERED, RESULTS, ROOT, SEED, STUDY, arms, digest, encode, modes, plan, sha, write_json,
)
from synthesis_focus_render import RATE, locked, read, waveform
from synthesis_focus_score import alignment, cluster_rate, read_scores, stats
from synthesis_focus_waveform import (
    ATTENUATION, ENERGY_DB, FILTERED, FRAME, LIFT_ST, MIN_FRAMES, RAW, Signal,
    classify, intervals, movement, neutral_intervals, requested, sustained,
)

PROTOCOL = RESULTS / "focus_waveform_protocol.json"
DEVELOPMENT = RESULTS / "focus_waveform_development.json"
REPORT = RESULTS / "focus_waveform.json"
TABLE = RESULTS / "focus_waveform.csv"
ORIGINAL = RESULTS / "focus_native.json"
EVIDENCE = RESULTS / "focus_native.csv"
PROGRAMS = (
    "scripts/synthesis_focus_waveform.py", "scripts/synthesis_focus_waveform_study.py",
    "scripts/synthesis_focus_native_run.py", "scripts/synthesis_focus_native_study.py",
    "scripts/synthesis_focus_render.py", "scripts/synthesis_focus_score.py", "scripts/synthesis_focus_study.py",
    "scripts/spoken_reasoning.py", "src/adaptive_s2s/textutil.py",
)
SIDES = ("a", "b")


def specification():
    prior = read(ORIGINAL)
    old = read(REGISTERED)["design"]["secondary"]
    if (old["both_delta_st_ge"], old["voiced_frames_minimum"]) != (LIFT_ST, MIN_FRAMES):
        raise ValueError("Thresholds must come from the original acoustic evaluation")
    if prior["settings"]["protocol"] != digest(REGISTERED) or prior["settings"]["selection"] != digest(CHOICE):
        raise ValueError("Native settings changed")
    if prior["rows"] != digest(EVIDENCE) or prior["signals"] != digest(STUDY / "held/signals.json"):
        raise ValueError("Native evidence changed")
    return dict(
        version=1, role="secondary_on_previously_opened_panel", human_judgments=0, promotion=False,
        inputs=dict(
            original=digest(ORIGINAL), table=prior["rows"], protocol=digest(REGISTERED), selection=digest(CHOICE),
            held=prior["signals"], development=read(CHOICE)["development_signals"],
            listener_replay=digest(ROOT / "experiments/encoder_v6/listener_synthesis.json"),
            cached_asr_index="af4d41b9bc31e70939d73711fb8de6aa7bb1aa85713877d1cc9ae5242decaff0",
        ),
        code={p: digest(ROOT / p) for p in PROGRAMS},
        versions={k: version(k) for k in ("numpy", "praat-parselmouth", "soundfile", "rapidfuzz")}
        | dict(praat=parselmouth.PRAAT_VERSION),
        sources=dict(
            duration="https://github.com/hexgrad/kokoro/blob/main/kokoro/model.py",
            timestamps="https://github.com/hexgrad/kokoro/blob/main/kokoro/pipeline.py",
            tracker="https://www.fon.hum.uva.nl/praat/manual/pitch_analysis_by_filtered_autocorrelation.html",
            emphasis="https://www.isca-archive.org/interspeech_2022/seshadri22_interspeech.html",
            position="https://doi.org/10.1016/j.wocn.2004.11.001",
            whisper="https://github.com/openai/whisper/discussions/1855",
        ),
        measurement=dict(
            reference="original_pcm_with_both_identical_zero_control_clocks", rate_hz=RATE,
            time_base="fixed_neutral_intervals_no_treatment_warp", unit="zero_based_word_occurrence",
            clock_validity="approximate_not_manually_aligned", speaker_and_speed="matched_within_pair",
            estimator="gaussian_lowpass_then_praat_raw_autocorrelation", settings=FILTERED, attenuation=ATTENUATION,
            shared="nearest_frame_within_half_step_voiced_in_both", min_frames=MIN_FRAMES,
            word="median_framewise_12log2_edited_over_neutral", minimum_st=LIFT_ST,
            decision="unique_max_over_measurable_words_with_both_alternatives_measured", tie_st=1e-6,
            pair_success="requested_index_wins_in_both_separate_renders", abstentions="failure",
            diagnostics=dict(
                shifts_samples=[-FRAME, FRAME], level="whole_window_rms_db", minimum_db=ENERGY_DB,
                relative_db="target_minus_median_other_delta", voiced_ms="frame_count_delta",
                duration_ms="reported_source_bounds_delta", asr_failure="independent_of_localization",
                run="midpoint_of_unique_longest_contiguous_lift_at_least_three_frames_before_reading_any_clock",
                clocks=["saved_whisper", "fixed_neutral", "per_render_source"],
                empty_render_clock="reuse_reference_only_if_pcm_identical", voiced_and_rms_clock="fixed_neutral",
                clock_contrast="original_q80_opposite_request_same_word_both_sides", raw=RAW,
            ),
        ),
        gate=dict(sham_false_localizations=0, pitch_only_required_pairs=4, pitch_only_total_pairs=8),
        bootstrap=dict(unit="sentence_both_voices", repetitions=5000, seed=SEED, ci=0.95),
    )


def original_scores():
    with EVIDENCE.open() as stream:
        rows = {r["id"]: r for r in csv.DictReader(stream)}
    if len(rows) != 432:
        raise ValueError("Expected all original held calls")
    return rows


def q80(track, spans, index):
    if spans:
        begin, end = spans[index]
        return track.q80(begin / RATE, end / RATE)
    return None


def clock_controls(folder, row, item, track, spans, current, previous, clocks):
    key = item["pcm_sha256"]
    if (previous["pcm_sha256"], previous["status"], previous["arm"]) != (key, item["status"], item["arm"]):
        raise ValueError("Render or abstention changed")
    spoken = read_scores(folder, "asr", key)["words"]
    clocks[key] = digest(folder / "asr" / (key + ".json"))
    aligned = alignment(row["words"], spoken)
    values = {}
    for side, index in row["targets"].items():
        timestamp = spoken[aligned[index]] if index in aligned else None
        heard = track.q80(timestamp["start"], timestamp["end"]) if timestamp else None
        original = previous[f"praat_{side}_st"]
        if heard != (float(original) if original else None):
            raise ValueError("Did not reproduce the original pitch measurement")
        values[f"asr_{side}"] = timestamp is not None
        if timestamp:
            values[f"asr_{side}_start"] = timestamp["start"]
            values[f"asr_{side}_end"] = timestamp["end"]
        values[f"whisper_{side}"] = heard
        values[f"fixed_{side}"] = q80(track, spans, index)
        values[f"source_{side}"] = q80(track, current, index)
        if spans and timestamp:
            begin, end = spans[index]
            first, last = timestamp["start"], timestamp["end"]
            values[f"midpoint_{side}_ms"] = 500 * (first + last - (begin + end) / RATE)
            values[f"overlap_{side}"] = max(0, min(end, last * RATE) - max(begin, first * RATE)) / (end - begin)
    return values


def measure_pair(folder, panel, row, previous, clocks):
    items = {arm: clip(folder, row, arm) for arm in arms(panel)}
    spans = neutral_intervals(items, row["words"])
    reference = items["neutral"]
    original = Signal.measure(waveform(folder, reference))
    entries = {}
    for arm, item in items.items():
        unchanged = item["pcm_sha256"] == reference["pcm_sha256"]
        signal = original
        if arm != "neutral":
            wave = waveform(folder, item)
            if not unchanged:
                signal = Signal.measure(wave)
        current = intervals(item, row["words"])
        borrowed = not current and unchanged and bool(spans)
        if borrowed:
            current = spans
        values = dict(
            sentence=row["id"], pair=row["pair"], suite=row["suite"], voice=row["voice"], speed=row["speed"],
            arm=arm, id=item["id"], pcm_sha256=item["pcm_sha256"], status=item["status"], unchanged=unchanged,
            samples=item["samples"], words=len(row["words"]), clock_words=len(spans), borrowed_clock=borrowed,
        )
        if arm != "neutral":
            values.update(sustained(original.filtered, signal.filtered))
            shifts = {offset: movement(original, signal, spans, offset) for offset in (-FRAME, 0, FRAME)}
            side = arm[-1]
            target = row["targets"][side]
            foil = row["targets"]["b" if side == "a" else "a"]
            values.update(
                target=target, foil=foil, repeated=row["words"][target].casefold() == row["words"][foil].casefold(),
                **requested(shifts[0], target, foil),
                early=classify(shifts[-FRAME], target, foil)["outcome"],
                late=classify(shifts[FRAME], target, foil)["outcome"],
            )
            values["position"] = "initial" if not target else "final" if target == len(row["words"]) - 1 else "medial"
            center = values["run_center_s"]
            if spans:
                values["fixed_start"], values["fixed_end"] = [v / RATE for v in spans[target]]
                if center is not None:
                    values["run_in_fixed"] = values["fixed_start"] <= center < values["fixed_end"]
            if spans and current:
                start, end = spans[target]
                left, right = current[target]
                values["duration_ms"] = ((right - left) - (end - start)) * 1000 / RATE
                values["start_ms"] = (left - start) * 1000 / RATE
            values["all_st"] = encode([v["pitch_st"] for v in shifts[0]])
        if panel == "held":
            saved = previous[item["id"]]
            values.update(clock_controls(folder, row, item, signal.raw, spans, current, saved, clocks))
            if values.get("run_center_s") is not None and values[f"asr_{arm[-1]}"]:
                key = f"asr_{arm[-1]}"
                values["run_in_asr"] = values[key + "_start"] <= values["run_center_s"] < values[key + "_end"]
        entries[arm] = values
    return entries


def contrast(pair, mode, clock):
    a, b = (pair[f"{mode}_{k}"] for k in SIDES)
    aa, ab, ba, bb = (r[f"{clock}_{k}"] for r in (a, b) for k in SIDES)
    if None in (aa, ab, ba, bb):
        return None
    return min(aa - ba, bb - ab) >= LIFT_ST


def rate(groups, flags):
    outcomes = [(g["neutral"]["sentence"], int(flag)) for g, flag in zip(groups, flags, strict=True)]
    return dict(count=sum(v for _, v in outcomes), **cluster_rate(outcomes))


def localized(pair, mode, field="outcome"):
    return all(pair[f"{mode}_{s}"][field] == "target" for s in SIDES)


def by_group(rows, name):
    result = {}
    for key in sorted({r[name] for r in rows}):
        subset = [r for r in rows if r[name] == key]
        result[key] = dict(
            requests=len(subset), unchanged=sum(r["unchanged"] for r in subset),
            localized=sum(r["outcome"] == "target" for r in subset),
        )
    return result


def clock_summary(groups, mode, rows):
    wins = {clock: [contrast(g, mode, clock) for g in groups] for clock in ("whisper", "fixed", "source")}
    comparisons = list(zip(wins["whisper"], wins["fixed"], strict=True))
    common = [(w, f) for w, f in comparisons if w is not None and f is not None]
    missing = [r for r in rows if not r[f"asr_{r['arm'][-1]}"]]
    return dict(
        matched_run_centers=dict(
            requests=sum("run_in_fixed" in r and "run_in_asr" in r for r in rows),
            fixed=sum(r["run_in_fixed"] for r in rows if "run_in_fixed" in r and "run_in_asr" in r),
            whisper=sum(r["run_in_asr"] for r in rows if "run_in_fixed" in r and "run_in_asr" in r),
        ),
        clock_replay={clock: dict(
            both=sum(v is True for v in values), measured=sum(v is not None for v in values),
        ) for clock, values in wins.items()},
        paired_clock_change=rate(groups, [int(bool(b)) - int(bool(a)) for a, b in comparisons]),
        common_clock_support=dict(pairs=len(common), whisper=sum(w for w, f in common), fixed=sum(f for w, f in common)),
        dropout=dict(
            missing_target=len(missing), missing_either=sum(not (r["asr_a"] and r["asr_b"]) for r in rows),
            localized_despite_missing_target=sum(r["outcome"] == "target" for r in missing),
        ),
    )


def summarize(groups, mode, held):
    rows = [g[f"{mode}_{s}"] for g in groups for s in SIDES]
    counts = Counter(r["outcome"] for r in rows)
    robust = [all(localized(g, mode, k) for k in ("early", "outcome", "late")) for g in groups]
    results = dict(
        requests=len(rows), unchanged=sum(r["unchanged"] for r in rows),
        status=by_group(rows, "status"), position=by_group(rows, "position"), voice=by_group(rows, "voice"),
        outcomes=dict(counts), target_above_threshold=sum(
            r.get("target_st") is not None and r["target_st"] >= LIFT_ST for r in rows
        ),
        energy_localized=sum(r.get("energy_winner") == r["target"] for r in rows),
        sustained=dict(
            unique=sum(r["run_center_s"] is not None for r in rows), tied=sum(r["run_tied"] for r in rows),
            target=sum(r.get("run_in_fixed", False) for r in rows),
        ),
        both=rate(groups, [localized(g, mode) for g in groups]),
        all_three_windows=rate(groups, robust),
        shifts={k: sum(localized(g, mode, k) for g in groups) for k in ("early", "late")},
        by_suite={name: dict(
            pairs=sum(g["neutral"]["suite"] == name for g in groups),
            both=sum(localized(g, mode) for g in groups if g["neutral"]["suite"] == name),
        ) for name in sorted({r["suite"] for r in rows})},
        metrics={key: stats(r.get(key) for r in rows) for key in (
            "target_st", "foil_st", "largest_other_st", "other_abs_st", "target_db", "relative_db", "duration_ms",
            "voiced_ms", "start_ms", "target_frames", "eligible_words", "run_frames",
        )},
    )
    if held:
        results.update(clock_summary(groups, mode, rows))
    return results


def measure(panel, spec):
    held = panel == "held"
    folder = STUDY / panel
    if digest(folder / "signals.json") != spec["inputs"][panel]:
        raise ValueError("Original audio manifest changed")
    previous = original_scores() if held else {}
    clocks = {}
    groups = [measure_pair(folder, panel, row, previous, clocks) for row in plan(panel)]
    rows = [item for g in groups for item in g.values()]
    if read(folder / "signals.json") != [{k: r[k] for k in ("id", "pcm_sha256", "samples")} for r in rows]:
        raise ValueError("Audio roster changed")
    clock_hash = sha((json.dumps(clocks, sort_keys=True, indent=2) + "\n").encode())
    if held and clock_hash != spec["inputs"]["cached_asr_index"]:
        raise ValueError("Cached Whisper clocks changed")
    results = {mode: summarize(groups, mode, held) for mode in modes(panel)}
    summary = dict(
        secondary=True, opened_panel=held, human_judgments=0, calls=len(rows),
        unique_pcm=len({r["pcm_sha256"] for r in rows}), results=results,
    )
    if held:
        prior = read(ORIGINAL)["results"]
        for mode, result in results.items():
            expected = prior[mode]["pitch"]
            original = dict(both=expected["both_count"], measured=expected["covered_pairs"])
            if result["clock_replay"]["whisper"] != original:
                raise ValueError("Original pitch comparisons did not replicate")
        summary["neutral_timing"] = {
            name: stats(g["neutral"].get(template.format(s)) for g in groups for s in SIDES)
            for name, template in (("whisper_minus_neutral_ms", "midpoint_{}_ms"), ("neutral_fraction", "overlap_{}"))
        }
        summary["localization_difference"] = {
            baseline: rate(groups, [int(localized(g, "native")) - int(localized(g, baseline)) for g in groups])
            for baseline in ("level", "prior")
        }
    return summary, rows


def freeze(spec):
    development = read(DEVELOPMENT)
    if development["specification"] != sha(encode(spec).encode()):
        raise ValueError("Development checks need to match the final measurement")
    sham, positive = (development["results"][mode] for mode in ("sham", "pitch"))
    rule = spec["gate"]
    if (
        sham["both"]["n"] != rule["pitch_only_total_pairs"]
        or sum(sham["outcomes"].get(k, 0) for k in ("target", "foil", "other")) != rule["sham_false_localizations"]
        or positive["both"]["n"] != rule["pitch_only_total_pairs"]
        or positive["both"]["count"] < rule["pitch_only_required_pairs"]
    ):
        raise ValueError("Development controls did not validate the measurement")
    return spec | dict(development_check=digest(DEVELOPMENT))


def run(stage):
    spec = specification()
    if stage == "develop":
        summary, _ = measure("development", spec)
        save = locked if PROTOCOL.exists() else write_json
        save(DEVELOPMENT, summary | dict(specification=sha(encode(spec).encode())))
        print({mode: values["both"]["count"] for mode, values in summary["results"].items()})
        return
    declared = freeze(spec)
    if stage == "freeze":
        locked(PROTOCOL, declared)
        print(digest(PROTOCOL))
        return
    if read(PROTOCOL) != declared:
        raise ValueError("Secondary protocol changed after the development check")
    summary, rows = measure("held", declared)
    output = io.StringIO()
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if TABLE.exists() and TABLE.read_text() != output.getvalue():
        raise ValueError("Refusing to replace an inconsistent result table")
    TABLE.write_text(output.getvalue())
    locked(REPORT, summary | dict(protocol=digest(PROTOCOL), table=digest(TABLE)))
    print({mode: values["both"]["count"] for mode, values in summary["results"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "freeze", "evaluate"))
    args = parser.parse_args()
    if os.environ.get("SYNTHESIS_FOCUS_PARENT") != str(os.getppid()):
        parser.error("Run a guarded measurement with synthesis_focus_waveform_guard.py")
    run(args.stage)
