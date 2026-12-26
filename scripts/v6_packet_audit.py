import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from adaptive_s2s.note_codec import LABELS, NoteCodec


def same(a, b, fields):
    for field in fields:
        if a.get(field) != b.get(field):
            raise ValueError(f"Changed {field} in the decoded note")


def check(original, decoded):
    same(original, decoded, ("text", "audio_ms", "focus", "delay_ms", "tick_ms", "context", "codes_per_stream"))
    for x, y in zip(original["tokens"], decoded["tokens"], strict=True):
        same(x, y, (*LABELS, "start_ms", "end_ms", "available_ms", "word_index"))
    error = 0.
    tones = focus = 0
    for x, y in zip(original["words"], decoded["words"], strict=True):
        same(x, y, ("text", "start", "end", "prob", "focus_id"))
        focus += "focus_id" in y
        p, q = x.get("tone_prefix"), y.get("tone_prefix")
        if (p is None) != (q is None):
            raise ValueError("Changed tone coverage")
        if p is None:
            continue
        tones += 1
        same(p, q, ("count", "target_end_ms", "available_ms"))
        if p["probs"].keys() != q["probs"].keys() or not p["probs"]:
            raise ValueError("Invalid tone vocabulary")
        for label, probability in p["probs"].items():
            delta = abs(probability - q["probs"][label])
            if not math.isfinite(delta):
                raise ValueError("Nonfinite tone probability")
            error = max(error, delta)
    tokens, words = decoded["tokens"], decoded["words"]
    size = 3 * len(tokens) + sum("event_id" in x for x in tokens)
    if "focus" in decoded:
        size += len(words)
    return {"tokens": len(tokens), "words": len(words), "focus": focus, "tones": tones, "tone_error": error, "code_bytes": size}


def replay(codec, trace):
    start = time.perf_counter_ns()
    packet = codec.pack(trace)
    packed = time.perf_counter_ns()
    restored = codec.unpack(packet)
    end = time.perf_counter_ns()
    details = check(trace, restored)
    details.update(packet_bytes=len(packet), pack_ms=(packed - start) / 1e6, unpack_ms=(end - packed) / 1e6)
    return restored, details


def run(args):
    import torch
    from v6_note_bench import (
        checked_entries,
        event_metrics,
        fingerprint,
        recording,
        select,
    )
    from v6_tokens import encode_note

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.types import Transcript
    from adaptive_s2s.word_focus import WordFocus

    torch.set_num_threads(1)
    runtime = AffectRuntime.load(args.model)
    raw = NoteCodec.from_units(runtime.units).serialize()
    codec = NoteCodec.load(raw)
    focus = WordFocus.load(args.focus, args.model) if args.focus else None
    model = {name: fingerprint(args.model / name) for name in ("ticks.onnx", "readout.pt")}
    if focus:
        model["focus"] = fingerprint(args.focus)
    split = "test" if args.test else "validation"
    ticks = args.seconds * 1000 // 80
    entries = select(checked_entries(), split, ticks)
    if not 0 < args.teams <= len(entries) or args.seconds < 2 or args.seconds % 2:
        raise ValueError("Expected available teams and an even duration")
    report = {"split": split, "seconds": args.seconds, "chunk": args.chunk, "context": "note", "model": model, "tables": len(raw),
                  "meetings": [], "words": "ami_reference"}
    for row in entries[:args.teams]:
        wave, words, labels = recording(row, ticks)
        transcript = Transcript(" ".join(w.text for w in words), words, source="locked")
        start = time.perf_counter()
        trace = encode_note(wave, runtime, runtime.units, transcript, args.chunk, "note", focus=focus)
        seconds = time.perf_counter() - start
        actual, result = replay(codec, trace)
        result.update(meeting=row["meeting"], team=row["team"], wave_sha=hashlib.sha256(wave).hexdigest(),
                      target_sha=hashlib.sha256(labels).hexdigest(), encode_s=seconds,
                      continuous=event_metrics(trace, labels), byte_only=event_metrics(actual, labels))
        report["meetings"].append(result)
        print(row["meeting"], result["tokens"], result["words"], result["focus"], result["packet_bytes"],
              result["tone_error"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--focus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--teams", type=int, default=5)
    parser.add_argument("--chunk", type=int, default=1)
    run(parser.parse_args())
