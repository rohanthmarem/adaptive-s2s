from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from importlib.metadata import version

import numpy as np
import soxr
from benchmark_synthesis_delivery import (
    ASR, BUNDLE, OUTPUT_RATE, STUDY, Inference, KokoroOnnxVoice, Probe, StudyFiles, TrialPitch, configuration,
    development_plan, digest, hash_array, holdout_plan, locked_choice, plans, recognize_all, rows,
)
from check_synthesis_contour import recognize, waveform
from evaluate_synthesis_delivery import align, new_edits, peak16, transcripts
from summarize_synthesis_contour import describe, rounded
from synthesis_study import ARMS, PRIOR, STRENGTHS, source_profile

from adaptive_s2s.causal_prosody import StyleDirective
from adaptive_s2s.textutil import tokens
from inkling_duplex.synthesis_contour import OUTPUT_OVERSAMPLE, OUTPUT_TRIGGER, PEAK_LIMIT, PITCH_INPUT, protect_output

FOLDER = STUDY / "levels"
SOURCES = {"prior": PRIOR, "holdout": STUDY / "holdout", "fresh": STUDY / "level_controls"}
LEVEL_TEXTS = (
    "Would you mind holding the door?",
    "Did you say thirty or thirteen boxes?",
    "I'll meet you by the front desk.",
)
NEW_VOICES = ("af_aoede", "af_jessica", "af_nicole", "af_river", "am_eric", "am_liam", "am_onyx", "am_santa")
STRESS_VOICES = ("bf_isabella", "bm_fable")


def fresh_plan():
    for index, text in enumerate(LEVEL_TEXTS):
        for voice in NEW_VOICES + STRESS_VOICES:
            for arm in ("fixed", "speed_h", "speed_u", "both_h", "both_u"):
                yield dict(
                    key=f"level-{index:02}-{voice}", arm=arm, text=text, voice=voice,
                    split="unseen" if voice in NEW_VOICES else "returning",
                )


def fresh_render():
    os.environ.update(INKLING_KOKORO_PITCH="1", INKLING_KOKORO_SAFE_LEVEL="0")
    voice = KokoroOnnxVoice(cpu_bundle=BUNDLE, cpu_threads=1)
    metadata = configuration(
        voice, "level_controls", texts=list(LEVEL_TEXTS), unseen=list(NEW_VOICES), returning=list(STRESS_VOICES),
    )
    files = StudyFiles(SOURCES["fresh"], metadata)
    requests = plans()[0]["contour"]
    probe = None
    for item in fresh_plan():
        if files.has(item):
            continue
        if probe is None:
            probe = Probe(voice)
        pcm, record = probe.render(item, requests[item["arm"]])
        if item["arm"].startswith("both_"):
            align(files.records[item["key"] + "-speed_" + item["arm"][-1] + ".wav"], record)
        files.save(record, pcm)


def originals():
    earlier = {(item["key"], arm) for item in development_plan() for arm in ARMS}
    later = {(item["key"], item["arm"]) for item in holdout_plan()}
    fresh = {(item["key"], item["arm"]) for item in fresh_plan()}
    for stage, expected in (("prior", earlier), ("holdout", later), ("fresh", fresh)):
        for clip in rows(SOURCES[stage] / "contour/renders.jsonl"):
            if stage == "prior" and clip["arm"].startswith("negative_"):
                continue
            if (clip["key"], clip["arm"]) not in expected:
                raise ValueError("Unexpected or duplicate clip in peak audit")
            expected.remove((clip["key"], clip["arm"]))
            yield stage, clip
        if expected:
            raise ValueError("Missing clips in peak audit")


def audit(before, after):
    if before.shape != after.shape or not np.isfinite(after).all() or after.dtype != before.dtype:
        raise ValueError("Level protection must preserve length and sample format")
    peak = float(np.abs(before).max())
    gain = float(np.abs(after).max()) / peak if peak else 1.0
    residual = float(np.abs(after - before * gain).max())
    if not 0 < gain <= 1.0 or residual > 2e-7:
        raise ValueError("Expected a single non-amplifying gain on the final waveform")
    changed = not np.array_equal(before, after)
    over = peak16(before)
    independent = soxr.resample(after, OUTPUT_RATE, 32 * OUTPUT_RATE, quality="VHQ")
    return dict(
        changed=changed, gain_db=20 * np.log10(gain), residual=residual,
        sample_before=peak, sample_after=float(np.abs(after).max()),
        peak16_before=over, peak16_after=peak16(after) if changed else over,
        peak32_after=float(np.abs(independent).max()),
    )


def render():
    profile, selection = locked_choice(STUDY)
    if json.loads((SOURCES["holdout"] / "contour/config.json").read_text())["selection_sha256"] != selection:
        raise ValueError("The holdout audio does not match the selected profile")
    os.environ.update(INKLING_KOKORO_PITCH="1", INKLING_KOKORO_SAFE_LEVEL="1")
    voice = KokoroOnnxVoice(cpu_bundle=BUNDLE, cpu_threads=1)
    metadata = configuration(
        voice, "levels", profile=profile, selection_sha256=selection,
        source_sha256={k: digest(v / "contour/renders.jsonl") for k, v in SOURCES.items()},
        trigger=OUTPUT_TRIGGER, limit=PEAK_LIMIT, oversampling=OUTPUT_OVERSAMPLE, quality="HQ",
        audit_oversampling=[16, 32], audit_quality="VHQ", soxr=version("soxr"),
    )
    files = StudyFiles(FOLDER, metadata)
    observer = Inference(voice)
    session = voice.tts._load().sess
    session.pitch = pitch = TrialPitch(session.pitch)
    checked = set()
    results = []
    for stage, clip in originals():
        before = waveform(SOURCES[stage], clip)
        after = protect_output(before)
        record = {k: clip[k] for k in ("key", "text", "voice", "split", "arm", "control")}
        record.update(stage=stage, original=clip["pcm_sha256"], protected=hash_array(after), **audit(before, after))
        group = (stage, clip["split"], clip["arm"], bool(clip["control"]))
        record["verified_native"] = record["changed"] or group not in checked
        if record["verified_native"]:
            checked.add(group)
            if record["changed"] and files.has(record):
                results.append(record)
                continue
            pitch.factor = 1
            if stage == "holdout" and clip["arm"].startswith(("hold_", "both_")):
                pitch.factor = STRENGTHS[source_profile(profile, clip["phonemes"])]
            voice.voice = clip["voice"]
            style = StyleDirective(**clip["style"]) if clip["style"] else None
            observer.calls.clear()
            actual = voice.synthesize(clip["text"], style)
            (feed, raw, _), = observer.calls
            if (
                not np.array_equal(actual, after) or feed[PITCH_INPUT].item() != clip["control"]
                or len(raw) != clip["raw_samples"] or any(hash_array(feed[k]) != h for k, h in clip["input_sha256"].items())
            ):
                raise ValueError(f"Final output does not reproduce the matched audit for {clip['file']}")
            if record["changed"]:
                files.save(record, actual)
        results.append(record)
    if len(files.records) != sum(r["changed"] for r in results):
        raise ValueError("Stale level audit records")
    (FOLDER / "peaks.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in results))
    print("Audited", len(results), "recordings, changed", len(files.records))


def metrics(group):
    changed = [r for r in group if r["changed"]]
    scores = dict(
        recordings=len(group), distinct=len({r["original"] for r in group}),
        changed=len(changed), changed_distinct=len({r["original"] for r in changed}),
        native_checked=sum(r["verified_native"] for r in group),
        gain_db=describe(r["gain_db"] for r in changed), max_residual=max(r["residual"] for r in group),
    )
    for field in ("sample_before", "sample_after", "peak16_before", "peak16_after", "peak32_after"):
        peaks = [r[field] for r in group]
        scores[field] = dict(maximum=max(peaks), overrange=sum(p >= 1 for p in peaks))
    for model in ASR:
        scores[model] = {
            name: sum(r[model][name] for r in changed)
            for name in ("changed_transcripts", "new_edits", "errors_before", "errors_after")
        }
    return scores


def summarize():
    results = rows(FOLDER / "peaks.jsonl")
    settings = json.loads((FOLDER / "contour/config.json").read_text())
    for stage, directory in SOURCES.items():
        if digest(directory / "contour/renders.jsonl") != settings["source_sha256"][stage]:
            raise ValueError("Source waveforms changed")
        for model in ASR:
            if (directory / f"{model}.json").read_bytes() != (FOLDER / f"{model}.json").read_bytes():
                raise ValueError("Reference and protected transcripts used different recognizers")
    originals_text = {stage: {m: transcripts(d, m) for m in ASR} for stage, d in SOURCES.items()}
    protected_text = {m: transcripts(FOLDER, m) for m in ASR}
    groups = defaultdict(list)
    for row, (stage, clip) in zip(results, originals(), strict=True):
        if row["stage"] != stage or row["original"] != clip["pcm_sha256"] or row["arm"] != clip["arm"]:
            raise ValueError("Missing or stale peak measurements")
        if row["changed"]:
            for m in ASR:
                before = originals_text[row["stage"]][m][row["original"]]
                after = protected_text[m][row["protected"]]
                row[m] = dict(
                    before=before, after=after, changed_transcripts=tokens(before) != tokens(after),
                    new_edits=new_edits(row["text"], before, after),
                    errors_before=recognize(row["text"], before)["number_normalized_errors"],
                    errors_after=recognize(row["text"], after)["number_normalized_errors"],
                )
        groups[stage].append(row)
        groups[stage + ("_active" if row["control"] else "_bypassed")].append(row)
        if stage == "fresh":
            groups["fresh_" + row["split"]].append(row)
    report = dict(config=settings, human_ratings=0, all=metrics(results), **{k: metrics(v) for k, v in groups.items()})
    (FOLDER / "observations.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in results))
    path = FOLDER / "summary.json"
    path.write_text(json.dumps(rounded(report), indent=2, allow_nan=False) + "\n")
    print(path, report["all"]["recordings"], report["all"]["peak16_after"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare final sample and interpolated peaks at matched delivery")
    parser.add_argument("action", choices=("render", *ASR, "summarize"))
    parser.add_argument("--fresh", action="store_true", help="Render or transcribe the independent level controls")
    args = parser.parse_args()
    os.nice(12)
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.action == "render":
        if args.fresh:
            fresh_render()
        else:
            render()
    elif args.action == "summarize":
        if args.fresh:
            parser.error("Summarize the protected clips together with their controls")
        summarize()
    else:
        recognize_all(SOURCES["fresh"] if args.fresh else FOLDER, args.action)
