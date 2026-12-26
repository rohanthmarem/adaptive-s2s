from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adaptive_s2s.acoustic import measure
from adaptive_s2s.textutil import tokens
from inkling_duplex.speech import OUTPUT_RATE


def unpack(directory, row):
    playback, rate = sf.read(directory / row["file"], dtype="float32")
    assert rate == OUTPUT_RATE and playback.ndim == 1 and np.isfinite(playback).all()
    end = 0
    clips = []
    for phrase in row["phrases"]:
        start = phrase["offset"]
        assert start == end + phrase["gap_samples"] and not np.any(playback[end:start])
        assert phrase["ready_ms"] >= phrase["confirmed_ms"]
        end = start + phrase["samples"]
        audio = playback[start:end]
        assert hashlib.sha256(audio.tobytes()).hexdigest() == phrase["pcm_sha256"]
        clips.append(audio)
    assert end == len(playback)
    return playback, clips


def compare_clip(text, reference, candidate):
    a = measure(reference, OUTPUT_RATE, text)
    b = measure(candidate, OUTPUT_RATE, text)
    row = dict(text=text, samples=len(reference), delta_samples=len(candidate) - len(reference))
    row["exact"] = bool(np.array_equal(reference, candidate))
    if len(reference) == len(candidate):
        diff = candidate.astype(np.float64) - reference
        row["peak_error"] = float(np.max(np.abs(diff)))
        if not row["exact"]:
            power = np.mean(reference.astype(np.float64) ** 2)
            row["snr_db"] = round(float(10 * np.log10(power / np.mean(diff ** 2))), 4)
    for key in ("rms_dbfs", "f0_median_hz", "f0_iqr_st", "pause_fraction", "articulation_time_s"):
        left, right = getattr(a, key), getattr(b, key)
        if left is not None and right is not None:
            row["abs_delta_" + key] = abs(right - left)
    return row


def recognizer():
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        "Systran/faster-whisper-base.en", local_files_only=True,
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
    )
    model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=1, num_workers=1, local_files_only=True)

    def transcript(samples):
        audio = soxr.resample(samples, OUTPUT_RATE, 16000)
        segments, _ = model.transcribe(
            audio, language="en", beam_size=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments)

    return transcript, Path(path).name


def recognize_pair(asr, expected, baseline, candidate):
    from rapidfuzz.distance.Levenshtein import distance

    ref = tokens(expected)
    left = asr(baseline)
    right = asr(candidate)
    return dict(
        baseline=left, candidate=right, words=len(ref), same=tokens(left) == tokens(right),
        baseline_errors=distance(ref, tokens(left)), candidate_errors=distance(ref, tokens(right)),
    )


def timing_control(asr, transcripts, a, b, clips_a, clips_b):
    def retime(phrases, clips):
        parts = []
        for phrase, clip in zip(phrases, clips, strict=True):
            assert len(clip) == phrase["samples"]
            parts.extend((np.zeros(phrase["gap_samples"], dtype=np.float32), clip))
        return np.concatenate(parts)

    candidate_at_baseline = asr(retime(a["phrases"], clips_b))
    baseline_at_candidate = asr(retime(b["phrases"], clips_a))
    return dict(
        candidate_at_baseline=candidate_at_baseline, baseline_at_candidate=baseline_at_candidate,
        matches_baseline_timing=tokens(candidate_at_baseline) == tokens(transcripts["baseline"]),
        matches_candidate_timing=tokens(baseline_at_candidate) == tokens(transcripts["candidate"]),
    )


def metrics(rows):
    clips = [c for r in rows for c in r["clips"]]
    results = dict(
        replies=len(rows), phrases=len(clips), identical=sum(c["exact"] for c in clips),
        length_changes=sum(c["delta_samples"] != 0 for c in clips),
        max_abs_delta_samples=max(abs(c["delta_samples"]) for c in clips),
    )
    for key in sorted({k for c in clips for k in c if k.startswith("abs_delta_") or k in ("peak_error", "snr_db")}):
        values = [c[key] for c in clips if key in c]
        results[key] = dict(n=len(values), minimum=min(values), median=float(np.median(values)), maximum=max(values))
    for stream in ("joined", "playback"):
        if stream not in rows[0]:
            continue
        pairs = [r[stream] for r in rows]
        words = sum(p["words"] for p in pairs)
        results[stream] = dict(
            words=words, same_transcript=sum(p["same"] for p in pairs),
            baseline_errors=sum(p["baseline_errors"] for p in pairs),
            candidate_errors=sum(p["candidate_errors"] for p in pairs),
            better=sum(p["baseline_errors"] > p["candidate_errors"] for p in pairs),
            worse=sum(p["baseline_errors"] < p["candidate_errors"] for p in pairs),
        )
    controls = [r["timing_control"] for r in rows if "timing_control" in r]
    if controls:
        results["timing_control"] = dict(
            differing_transcripts=len(controls),
            both_follow_gaps=sum(c["matches_baseline_timing"] and c["matches_candidate_timing"] for c in controls),
        )
    return results


def main():
    parser = argparse.ArgumentParser(description="Audit confirmed phrase audio and replayed gaps from benchmark_synthesis.py")
    parser.add_argument("directory", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--asr", action="store_true", help="Transcribe on one CPU thread with the local Whisper base.en cache")
    args = parser.parse_args()
    directory = args.directory
    records = [json.loads(s) for s in (directory / "measurements.jsonl").read_text().splitlines()]
    left = [r for r in records if r["arm"] == args.baseline]
    right = [r for r in records if r["arm"] == args.candidate]
    if not left or len(left) != len(right):
        parser.error("need both arms with the same number of replies")
    report = dict(baseline=args.baseline, candidate=args.candidate)
    if args.asr:
        asr, snapshot = recognizer()
        report["asr"] = dict(
            model="Systran/faster-whisper-base.en", snapshot=snapshot, precision="int8", threads=1,
            versions={k: version(k) for k in ("faster-whisper", "ctranslate2", "soxr", "rapidfuzz")},
        )
    label = f"quality-{args.baseline}-{args.candidate}"
    rows = []
    with (directory / f"{label}.jsonl").open("w") as log:
        for a, b in zip(left, right, strict=True):
            assert all(a[key] == b[key] for key in ("id", "round", "speed"))
            phrases = [p["text"] for p in a["phrases"]]
            assert phrases == [p["text"] for p in b["phrases"]]
            play_a, clips_a = unpack(directory, a)
            play_b, clips_b = unpack(directory, b)
            clips = [compare_clip(t, x, y) for t, x, y in zip(phrases, clips_a, clips_b, strict=True)]
            row = dict(id=a["id"], round=a["round"], speed=a["speed"], clips=clips)
            if args.asr:
                text = " ".join(phrases)
                row["joined"] = recognize_pair(asr, text, np.concatenate(clips_a), np.concatenate(clips_b))
                if a["gap_ms"] or b["gap_ms"]:
                    row["playback"] = recognize_pair(asr, text, play_a, play_b)
                    if not row["playback"]["same"] and all(c["delta_samples"] == 0 for c in clips):
                        row["timing_control"] = timing_control(asr, row["playback"], a, b, clips_a, clips_b)
                else:
                    row["playback"] = row["joined"]
            rows.append(row)
            print(json.dumps(row), file=log, flush=True)
    report.update(metrics(rows))
    summary = json.dumps(report, indent=2, allow_nan=False)
    (directory / f"{label}.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
