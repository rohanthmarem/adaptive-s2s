import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from adaptive_s2s.acoustic_tokens import TICK_MS, AcousticUnits
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.asr import WhisperASR
from adaptive_s2s.delivery_model import RATE, SAMPLES
from adaptive_s2s.rolling_affect import RollingAffect


@torch.inference_mode()
def tokenize(audio, path, transcript=None, chunk=1, context="turn"):
    if context not in ("turn", "rolling"):
        raise ValueError("Expected either turn or rolling context")
    if chunk <= 0:
        raise ValueError("A chunk must contain at least one tick")
    runtime = AffectRuntime.load(path)
    units = runtime.units or AcousticUnits.load(path)
    stream = RollingAffect(runtime) if context == "rolling" else runtime.stream()
    n = len(audio) // SAMPLES
    for start in range(0, n, chunk):
        stream.push(audio[start * SAMPLES : min(start + chunk, n) * SAMPLES])
    words = transcript.words if transcript else []
    if isinstance(stream, RollingAffect):
        timeline = stream.timeline(words, units)
    else:
        hidden = torch.cat(stream.segments, dim=1)[0] if n else torch.empty(0, units.weight.size(1))
        timeline = runtime.timeline(hidden, words, units)
    for word, original in zip(timeline["words"], words, strict=True):
        word["prob"] = original.prob
    return {
        **timeline,
        "sample_rate": RATE,
        "audio_ms": len(audio) * 1000 / RATE,
        "uncovered_tail_ms": len(audio) * 1000 / RATE - len(timeline["tokens"]) * TICK_MS,
        "text": transcript.text if transcript else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asr")
    parser.add_argument("--context", choices=["turn", "rolling"], default="turn")
    args = parser.parse_args()
    torch.set_num_threads(1)
    wave, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(wave.mean(1))
    if rate != RATE:
        x = soxr.resample(x, rate, RATE)
    text = WhisperASR(args.asr).transcribe(x) if args.asr else None
    result = tokenize(x, args.encoder, text, context=args.context)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(len(result["tokens"]), "token pairs", len(result["words"]), "words", result["uncovered_tail_ms"], "ms tail")
