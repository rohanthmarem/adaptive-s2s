from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark_policy_planner import (
    decisions,
    predict,
    ranking,
    swapped,
    threshold_audit,
)
from policy_ami import CHECKPOINT, DATA, DEST, eligible, evaluation_rows
from policy_icsi import digest
from train_policy_planner import ARTIFACT

from inkling_duplex.policy_planner import ReplyPlanner

RECORDINGS = {
    "ES2014d": "5293a8197d393e61b06d4c5ea1bf3b340a8a77178ba6facacd6be32bd6978005",
    "TS3003d": "ece4a41c37c1092c737d1dfe313afb18248364625991f745fed4b372c3c67eb3",
    "TS3008d": "b52dd29a8e0d9b0a6bf19d0fe92a17b83786ec7424c6798304cd69e7c243f076",
}


def aligned_audio(stream, words):
    rate = stream.samplerate
    first = math.floor(words[0][1] * rate)
    last = math.floor(words[-1][2] * rate)
    if first < 0 or last <= first or last > stream.frames:
        raise ValueError("Invalid recording interval")
    stream.seek(first)
    audio = stream.read(last - first, dtype="float32")
    relative = [(w, max(0, a - first / rate), min(len(audio) / rate, b - first / rate)) for w, a, b in words]
    return audio, relative


def with_noise(audio, key):
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    noise = np.random.default_rng(seed).standard_normal(len(audio)).astype(np.float32)
    rms = np.sqrt(np.mean(audio**2))
    scale = rms / (np.sqrt(10 * np.mean(noise**2)))
    return np.clip(audio + noise * scale, -1, 1).astype(np.float32)


def replay(data, records, model, q, planner):
    from adaptive_s2s.causal_prosody import RATE, CausalProsodyAnalyzer

    by_id = {r["key"]: r for r in records if r["meeting"] in RECORDINGS}
    variants = defaultdict(list)
    for meeting, expected in RECORDINGS.items():
        path = data / "audio_samples" / f"{meeting}.Mix-Headset.wav"
        if digest(path) != expected:
            raise ValueError(f"Wrong AMI recording {meeting}")
        turns = map(json.loads, (data / "turns" / f"{meeting}.jsonl").read_text().splitlines())
        turns = sorted(filter(eligible, turns), key=lambda r: r["words"][0][1])
        last = {}
        sessions = defaultdict(lambda: CausalProsodyAnalyzer(model, q))
        with sf.SoundFile(path) as stream:
            if stream.channels != 1 or stream.samplerate != RATE:
                raise ValueError("Expected 16kHz mono")
            for item in turns:
                row = by_id[item["da_id"]]
                text = row["text"]
                words = item["words"]
                speaker = row["speaker"]
                if row["meeting"] != meeting or item["global_speaker"] != speaker or item["split"] != "test":
                    raise ValueError("Mismatched evaluation speaker or split")
                if " ".join(" ".join(w[0] for w in words).split()) != text or words[0][1] < last.get(
                    speaker, 0
                ):
                    raise ValueError("Mismatched transcript or noncausal turn order")
                last[speaker] = words[-1][2]
                audio, times = aligned_audio(stream, words)
                variants["cached"].append(row)
                for name, signal, timing in (
                    ("aligned", audio, times),
                    ("no_word_times", audio, None),
                    ("prior_turns", audio, times),
                    ("quarter_gain", audio * 0.25, times),
                    ("noise_10db", with_noise(audio, row["key"]), times),
                    ("silence", np.zeros_like(audio), times),
                ):
                    analyzer = sessions[speaker] if name == "prior_turns" else CausalProsodyAnalyzer(model, q)
                    observed = analyzer.analyze(signal, text, timing)
                    span = observed.spans[-1]
                    cue = observed.formatted
                    if planner.plan(text, cue, span=span) != planner.plan(text, cue):
                        raise ValueError("Live final evidence disagrees with cue string")
                    variants[name].append(row | {"cue": cue, "span": {"evidence": span.evidence}})
    if len(variants["aligned"]) != len(by_id):
        raise ValueError("Incomplete replay")
    return variants


def compare(variants, planner):
    aligned = predict(variants["aligned"], planner)
    y = aligned.y
    m = planner.threshold
    report = {
        "n": len(y),
        "positive": int(y.sum()),
        "speakers": len({r["speaker"] for r in variants["aligned"]}),
        "text": ranking(y, aligned.text) | decisions(y, aligned.text >= m),
        "aligned_threshold_audit": threshold_audit(aligned, planner),
    }
    for key, rows in variants.items():
        pred = predict(rows, planner)
        if not np.array_equal(aligned.text, pred.text) or not np.array_equal(y, pred.y):
            raise ValueError("Transcript changed between signal conditions")
        if key == "silence" and (pred.reliable.any() or not np.array_equal(pred.text, pred.fused)):
            raise ValueError("Silent waveform changed the learned plan")
        decision = pred.fused >= m
        result = {
            "reliable": int(pred.reliable.sum()),
            "evidence": dict(Counter(r["span"]["evidence"] for r in rows)),
            "voice_changes_from_aligned": int(np.sum(pred.voice != aligned.voice)),
            "manual_flips_from_aligned": int(np.sum(pred.manual != aligned.manual)),
            "fused_flips_from_aligned": int(np.sum(decision != (aligned.fused >= m))),
            "fused_flips_from_text": int(np.sum(decision != (aligned.text >= m))),
            "manual": decisions(y, pred.manual),
            "fused": ranking(y, pred.fused) | decisions(y, decision),
        }
        if key in ("aligned", "no_word_times"):
            result["speaker_length_swap"] = swapped(rows, planner, pred)
        report[key] = result
    return report


def main():
    import torch

    from adaptive_s2s.causal_prosody import load_causal_student

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--observations", type=Path, default=DEST)
    parser.add_argument("--out", type=Path, default=Path("experiments/policy/recordings.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, q, fingerprint = load_causal_student(CHECKPOINT)
    inputs = json.loads((args.observations / "ami_inputs.json").read_text())
    if fingerprint != inputs["checkpoint"] or next(model.parameters()).device.type != "cpu":
        raise ValueError("Expected the frozen CPU acoustic model")
    if json.loads(ARTIFACT.read_text())["selection"]["train_sha256"] != inputs["train"]["sha256"]:
        raise ValueError("Wrong planner training set")
    planner = ReplyPlanner.from_file(ARTIFACT)
    all_rows, novel = evaluation_rows(args.observations)
    variants = replay(args.data, all_rows, model, q, planner)
    novel_ids = {r["key"] for r in novel}
    result = {
        "recordings": RECORDINGS,
        "checkpoint": fingerprint,
        "planner": digest(ARTIFACT),
        "available_test_audio": compare(variants, planner),
        "novel_exchange": compare(
            {k: [r for r in v if r["key"] in novel_ids] for k, v in variants.items()}, planner
        ),
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for label in ("available_test_audio", "novel_exchange"):
        print(label, result[label]["n"])
        for key in variants:
            item = result[label][key]
            print(
                key,
                item["reliable"],
                item["voice_changes_from_aligned"],
                item["fused_flips_from_text"],
                item["fused"]["tp"],
                item["fused"]["fp"],
                item["fused"]["ap"],
            )


if __name__ == "__main__":
    main()
