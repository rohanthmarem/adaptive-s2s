from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from benchmark_synthesis_contour import BACKENDS, DESTINATION, OUTPUT_RATE, hash_array, rows, schedule

from adaptive_s2s.acoustic import speech_mask
from adaptive_s2s.textutil import tokens

RATE = 16000
STEP = 160
NUMBER_WORDS = {
    word: str(i)
    for i, word in enumerate((
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen"
    ).split())
}
NUMBER_WORDS.update({w: str(10 * i) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})


def waveform(directory, row):
    audio, rate = sf.read(directory / row["backend"] / row["file"], dtype="float32")
    if (
        rate != OUTPUT_RATE or audio.shape != (row["samples"],) or not np.isfinite(audio).all()
        or hash_array(audio) != row["pcm_sha256"]
    ):
        raise ValueError(f"Audio does not match {row['file']}")
    return audio


def peak_audit(directory):
    root = directory / "contour"
    config = json.loads((root / "config.json").read_text())
    groups = defaultdict(list)
    for clip in rows(root / "renders.jsonl"):
        if clip["arm"].startswith("negative_"):
            continue
        audio = waveform(directory, clip)
        values = dict(native=clip["native_peak"], played=float(np.abs(audio).max()))
        for factor in (4, 16):
            interpolated = soxr.resample(audio, OUTPUT_RATE, factor * OUTPUT_RATE, quality="VHQ")
            values[f"peak_{factor}x"] = float(np.abs(interpolated).max())
        groups[clip["split"], "active" if clip["control"] else "neutral"].append(values)
    report = {"config": config, "soxr": version("soxr"), "quality": "VHQ"}
    for (split, condition), records in groups.items():
        metrics = {"clips": len(records)}
        for field in records[0]:
            levels = [r[field] for r in records]
            metrics[field] = dict(overrange=sum(v >= 1 for v in levels), maximum=max(levels))
        report.setdefault(split, {})[condition] = metrics
        print(split, condition, metrics)
    (directory / "peaks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def validated(directory, split):
    cases = {}
    for backend in BACKENDS:
        records = rows(directory / backend / "renders.jsonl")
        present = {r["file"]: r for r in records if r.get("split") == split}
        if len(present) != sum(r.get("split") == split for r in records):
            raise ValueError("Duplicate render")
        for _, block, arm, style in schedule(split, backend):
            name = f"{block['key']}-{arm}.wav"
            row = present.pop(name, None)
            expected = dict(**block, arm=arm, backend=backend, style=asdict(style) if style else None)
            if row is None or any(row.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Missing or stale render {name}")
            waveform(directory, row)
            cases.setdefault(row["key"], {})[backend, arm] = row
        if present:
            raise ValueError("Unexpected renders")
    return cases


def pitch(frames, active):
    centered = frames - frames.mean(1, keepdims=True)
    power = np.abs(np.fft.rfft(centered, 1024)) ** 2
    acf = np.fft.irfft(power, 1024)
    energy = np.pad(np.cumsum(centered**2, axis=1), ((0, 0), (1, 0)))
    lags = np.arange(RATE // 500 - 1, RATE // 60 + 2)
    overlap = energy[:, frames.shape[1] - lags] + energy[:, -1:] - energy[:, lags]
    correlation = 2 * acf[:, lags] / np.maximum(1e-12, overlap)
    mid = correlation[:, 1:-1]
    peak = (mid >= correlation[:, :-2]) & (mid > correlation[:, 2:])
    scores = np.where(peak, mid - 0.04 * np.log2(lags[1:-1] / 32), -np.inf)
    best = scores.argmax(1) + 1
    left, center, right = (correlation[np.arange(len(best)), best + i] for i in (-1, 0, 1))
    correction = 0.5 * (right - left) / np.maximum(2 * center - left - right, 1e-12)
    voiced = active & (center >= 0.55) & peak.any(axis=1)
    frequency = RATE / (lags[best] + correction.clip(-0.5, 0.5))
    return np.where(voiced, frequency, 0.0), center


def acoustics(pcm, head, raw_samples):
    from adaptive_s2s.causal_prosody import MEL, WIN, _frame_pitch_autocorr

    padded = np.pad(pcm, (head, raw_samples - head - len(pcm)))
    mono = soxr.resample(padded, OUTPUT_RATE, RATE).astype(np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(mono, WIN // 2), WIN)[::STEP]
    db = 10 * np.log10(np.maximum(1e-12, np.mean(frames**2, axis=1)))
    active = speech_mask(db)
    where = np.flatnonzero(active)
    if not len(where):
        raise ValueError("No active speech in render")
    f0, strength = pitch(frames, active)
    causal, _ = _frame_pitch_autocorr(frames, db)
    causal[~active] = 0
    spectrum = np.abs(np.fft.rfft(frames[active] * np.hanning(WIN), 1024)) ** 2
    mel = np.log(np.maximum(1e-10, np.einsum("ij,jk->ik", spectrum, MEL)))
    k = np.arange(1, 13)
    basis = np.cos(np.pi * (np.arange(mel.shape[1])[:, None] + 0.5) * k / mel.shape[1])
    mfcc = np.einsum("ij,jk->ik", mel, basis)
    embedding = np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)])
    high = np.abs(np.fft.rfft(pcm[:len(pcm) // 240 * 240].reshape(-1, 240) * np.hanning(240))) ** 2
    oversampled = soxr.resample(pcm, OUTPUT_RATE, 4 * OUTPUT_RATE)
    return dict(
        f0=f0, causal=causal, embedding=embedding, active=active, start=where[0], stop=where[-1] + 1,
        strength=float(np.median(strength[f0 > 0])) if (f0 > 0).any() else None,
        high_db=float(10 * np.log10(max(1e-12, high[:, 80:].sum() / high.sum()))),
        rms_db=float(10 * np.log10(np.mean(pcm**2))), peak=float(np.max(np.abs(pcm))),
        peak_4x=float(np.max(np.abs(oversampled))),
        jump=float(np.max(np.abs(np.diff(pcm)))), clipped=int((np.abs(pcm) >= 1).sum()),
        boundary=float(np.abs(pcm[[0, -1]]).max()),
    )


def regions(speech):
    third = (speech["stop"] - speech["start"]) // 3
    return {
        "opening": slice(speech["start"], speech["start"] + third),
        "middle": slice(speech["start"] + third, speech["stop"] - third),
        "end": slice(speech["stop"] - third, speech["stop"]),
    }


def median_st(hz):
    voiced = hz[hz > 0]
    return float(np.median(12 * np.log2(voiced))) if len(voiced) else None


def matched(a, b, method="f0"):
    first, second = a[method], b[method]
    if first.shape != second.shape:
        raise ValueError("Matched frames must be aligned to a shared synthesis clock")
    joint = (first > 0) & (second > 0)
    ratios = np.divide(second, first, where=joint, out=np.zeros_like(first))
    shift = {region + "_st": median_st(ratios[span]) for region, span in regions(a).items()}
    mask = a["active"] & ~b["active"]
    lost = np.diff(np.flatnonzero(~np.r_[False, mask, False])) - 1
    return dict(
        **shift, joint_frames=int(joint.sum()), voicing_flips=float(np.mean((first > 0) != (second > 0))),
        lost_ms=int(lost.max() * 10), large_steps=int((np.abs(12 * np.log2(ratios[joint])) > 6).sum()),
    )


def recognize(reference, heard):
    from rapidfuzz.distance import Levenshtein

    def numbers(words):
        return [NUMBER_WORDS.get(w, w) for w in words]

    words, decoded = tokens(reference), tokens(heard)
    return dict(
        words=len(words), errors=Levenshtein.distance(words, decoded), transcript=heard,
        number_normalized_errors=Levenshtein.distance(numbers(words), numbers(decoded)),
    )


def ctc_input(audio, shifted=False):
    samples = soxr.resample(audio, OUTPUT_RATE, RATE)
    return np.pad(samples, (RATE // 100, 0)) if shifted else samples


def recognizer(model):
    if model == "whisper":
        from check_synthesis import recognizer as whisper

        transcribe, revision = whisper()
        return transcribe, dict(
            model="Systran/faster-whisper-base.en", revision=revision, beam_size=1, precision="int8",
            faster_whisper=version("faster-whisper"), ctranslate2=version("ctranslate2"),
        )
    from benchmark_policy_check_asr import ASR, REVISION, WEIGHTS, recognize as ctc

    config = dict(model=ASR, revision=REVISION, weights_sha256=WEIGHTS, decoder="greedy", onnxruntime=version("onnxruntime"))
    shifted = model == "ctc_shifted"
    if shifted:
        config["leading_silence_ms"] = 10
    return lambda x: ctc(ctc_input(x, shifted)), config


def transcribe(directory, model):
    items = {}
    for backend in BACKENDS:
        for row in rows(directory / backend / "renders.jsonl"):
            items.setdefault(row["pcm_sha256"], row)
    if not items:
        raise ValueError("No completed renders")
    log = directory / f"{model}.jsonl"
    done = {r["pcm_sha256"] for r in rows(log)}
    decode, config = recognizer(model)
    config.update(cpu_threads=1, soxr=version("soxr"), rapidfuzz=version("rapidfuzz"))
    meta = directory / f"{model}.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError("ASR configuration changed")
    meta.write_text(json.dumps(config, indent=2) + "\n")
    with log.open("a") as stream:
        for i, (fingerprint, row) in enumerate(items.items()):
            if fingerprint not in done:
                text = decode(waveform(directory, row))
                print(json.dumps(dict(pcm_sha256=fingerprint, transcript=text)), file=stream, flush=True)
                print(i + 1, "/", len(items), model, row["file"], text, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Check rendered peak levels or transcribe distinct local waveforms")
    parser.add_argument("model", choices=("whisper", "ctc", "ctc_shifted", "peaks"))
    parser.add_argument("--directory", type=Path, default=DESTINATION)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.model == "peaks":
        peak_audit(args.directory)
    else:
        transcribe(args.directory, args.model)


if __name__ == "__main__":
    main()
