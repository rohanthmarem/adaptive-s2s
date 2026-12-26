import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from adaptive_s2s.acoustic_tokens import TICK_MS, AcousticUnits, matching_words
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.asr import WhisperASR
from adaptive_s2s.delivery_model import RATE, SAMPLES


def tokenize(audio, path, transcript=None, chunk=1):
    units = AcousticUnits.load(path)
    stream = AffectRuntime.load(path).stream()
    n = len(audio) // SAMPLES
    tokens = []
    for start in range(0, n, chunk):
        stream.push(audio[start * SAMPLES : min(start + chunk, n) * SAMPLES])
        tokens.extend(units.decode(stream.segments[-1][0], start))
    words = transcript.words if transcript else []
    indices = matching_words(tokens, words)
    return {
        "sample_rate": RATE, "tick_ms": TICK_MS, "delay_ms": units.lag * TICK_MS,
        "audio_ms": len(audio) * 1000 / RATE, "uncovered_tail_ms": len(audio) * 1000 / RATE - len(tokens) * TICK_MS,
        "codes_per_stream": units.size, "words": [asdict(w) for w in words],
        "text": transcript.text if transcript else None,
        "tokens": [asdict(t) | {"word_index": i} for t, i in zip(tokens, indices, strict=True)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asr")
    args = parser.parse_args()
    torch.set_num_threads(1)
    wave, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(wave.mean(1))
    if rate != RATE:
        x = soxr.resample(x, rate, RATE)
    text = WhisperASR(args.asr).transcribe(x) if args.asr else None
    result = tokenize(x, args.encoder, text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(len(result["tokens"]), "token pairs", len(result["words"]), "words", result["uncovered_tail_ms"], "ms tail")
