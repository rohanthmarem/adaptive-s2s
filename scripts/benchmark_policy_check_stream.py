from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark_policy_audio import with_noise
from benchmark_policy_check import (
    Evaluation,
    eligible,
    evaluate,
    load_experiment,
    pair_report,
)
from benchmark_policy_planner import decisions, ranking
from policy_check_data import DATA, DEST, digest
from policy_icsi import causal_frames
from train_policy_check import ARTIFACT

from inkling_duplex.policy_check import contour

RESULTS = Path("experiments/policy/check_stream.json")
PITCH_FEATURES = (
    "rise",
    "end",
    "start",
    "spread",
    "drift",
    "up",
    "down",
    "rank",
    "max_step",
    "min_step",
    "stable",
    "weighted",
)


def reverse_pitch(frames):
    x = frames.copy()
    voiced = np.flatnonzero(x[:, 36] > 0)
    x[voiced, 33:35] = x[voiced[::-1], 33:35]
    return x


def vary_pitch_features(model, features, *, keep):
    if not features:
        return 0.0
    masked = {
        k: v if k.startswith(PITCH_FEATURES) == keep else model.voice.means[k] for k, v in features.items()
    }
    return model.strength * model.voice(masked)


def replay(path, rows, model, timings):
    from adaptive_s2s.causal_prosody import HOP, RATE, extract_causal_frames

    rolling = causal_frames(path)
    with sf.SoundFile(path) as stream:
        if stream.samplerate != RATE or stream.channels != 1 or stream.subtype != "PCM_16":
            raise ValueError("Expected 16 kHz mono signed 16-bit SBC audio")
        for row in rows:
            begin, end = row["start"], row["end"]
            stream.seek(begin * HOP)
            audio = stream.read((end - begin) * HOP, dtype="float32")
            if len(audio) != (end - begin) * HOP:
                raise ValueError(f"Truncated raw speech for {row['key']}")
            t0 = time.perf_counter_ns()
            cold, _, state = extract_causal_frames(audio)
            t1 = time.perf_counter_ns()
            plan = model.plan(row["text"], cold)
            t2 = time.perf_counter_ns()
            timings.append(((t1 - t0) / 1e6, (t2 - t1) / 1e6))
            noise = with_noise(audio, row["key"])
            noisy = extract_causal_frames(noise)[0]
            if model.plan(row["text"], noisy, evidence="weak") != model.plan(row["text"], mode="text"):
                raise ValueError("Weak evidence did not revert to text")
            silence = extract_causal_frames(np.zeros(10 * HOP, np.float32), state)[0]
            features = {
                "pcm_continuous": contour(rolling[begin:end]),
                "pcm_fresh": contour(cold),
                "gain_minus12db": contour(extract_causal_frames(audio * 10 ** (-12 / 20))[0]),
                "noise_10db": contour(noisy),
                "end_100ms_early": contour(cold[:-5]),
                "silence_200ms": contour(np.vstack((cold, silence))),
                "reversed_pitch": contour(reverse_pitch(cold)),
            }
            scores = {key: model.strength * model.voice(x) for key, x in features.items()}
            fresh = features["pcm_fresh"]
            scores["pitch_features_only"] = vary_pitch_features(model, fresh, keep=True)
            scores["without_pitch_features"] = vary_pitch_features(model, fresh, keep=False)
            if (model.score(row["text"]) + scores["pcm_fresh"] >= model.threshold) != (
                plan.action == "answer_check"
            ):
                raise ValueError("Replayed plan and runtime differ")
            yield scores, {key for key, v in features.items() if v}


def assess(args, split, timings):
    model, budget, rows, _, meta = load_experiment(args.data, args.model, split)
    active = [r for r in rows if eligible(r)]
    ev = evaluate(active, model, budget)
    scores = defaultdict(list)
    usable = Counter()
    inputs = {}
    for meeting, records in groupby(active, key=lambda row: row["meeting"]):
        path = args.sbc / "audio" / f"{meeting}.wav"
        inputs[meeting] = digest(path)
        for values, heard in replay(path, records, model, timings):
            for k, v in values.items():
                scores[k].append(v)
            usable.update(heard)
        print(split, meeting, len(scores["pcm_fresh"]), flush=True)
    report = {}
    baseline = ev.words >= ev.threshold
    cold = ev.words + np.array(scores["pcm_fresh"]) >= ev.threshold
    for key, delta in scores.items():
        view = Evaluation(active, ev.y, ev.words, np.array(delta), ev.threshold, ev.budget)
        pred = view.fused >= ev.threshold
        matched = pair_report(view, require_voice=False)
        report[key] = (
            ranking(ev.y, view.fused)
            | decisions(ev.y, pred)
            | {
                "usable": usable.get(key, usable["pcm_fresh"]),
                "different_from_text": int(np.sum(pred != baseline)),
                "different_from_fresh": int(np.sum(pred != cold)),
                "same_word_rank_accuracy": matched["fused_rank_accuracy"],
            }
        )
    return {
        "inputs_sha256": meta["sha256"],
        "pcm_sha256": inputs,
        "weak_noise_differences": 0,
        "cached": ev.metrics(),
        "same_words": pair_report(ev, require_voice=False),
        "replay": report,
    }


def main():
    import torch

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--sbc", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--timings", type=Path, default=DEST / "stream_timings.json")
    args = parser.parse_args()
    timings = []
    output = {"policy_sha256": digest(args.model)}
    for split in ("validation", "test"):
        output[split] = assess(args, split, timings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n")
    times = np.array(timings)
    summary = {
        "n": len(times),
        "quantiles": [50, 95, 99],
        "fresh_features_ms": np.percentile(times[:, 0], [50, 95, 99]).tolist(),
        "plan_ms": np.percentile(times[:, 1], [50, 95, 99]).tolist(),
    }
    args.timings.parent.mkdir(parents=True, exist_ok=True)
    args.timings.write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
