from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from adaptive_s2s.note_asr import NoteASR


def mono(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32")
    audio = wave if wave.ndim == 1 else wave.mean(axis=1)
    return audio if rate == 16000 else soxr.resample(audio, rate, 16000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--event-head", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asr", default="base.en")
    parser.add_argument("--word-focus", type=Path)
    args = parser.parse_args()
    paths = [args.out.with_suffix(ext) for ext in (".s2n", ".s2b", ".json")]
    for path in paths:
        if path.exists() or path.resolve() == args.audio.resolve():
            parser.error(f"Output already exists: {path}")

    audio = mono(args.audio)
    transcript = NoteASR(args.asr).transcribe(audio)

    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.event_stream import EventProfile
    from adaptive_s2s.note_codec import NoteCodec
    from scripts.v6_event_note import encode_note, packet

    torch.set_num_threads(1)
    profile = EventProfile.load(args.event_head, args.encoder)
    runtime = AffectRuntime.load(args.encoder)
    codec = NoteCodec.from_units(runtime.units)
    head = None
    if args.word_focus:
        from adaptive_s2s.word_focus import WordFocus

        head = WordFocus.load(args.word_focus, args.encoder)
    trace = encode_note(audio, runtime, profile, transcript, chunk=32, focus=head)
    raw, table = packet(trace, codec)
    body = (json.dumps(trace, ensure_ascii=False, allow_nan=False) + "\n").encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path, data in zip(paths, (raw, table, body), strict=True):
        with path.open("xb") as dest:
            dest.write(data)
    print(
        len(trace["tokens"]),
        "tokens",
        len(trace["words"]),
        "words",
        len(trace["alerts"]),
        "alerts",
        len(raw),
        "bytes",
    )


if __name__ == "__main__":
    main()
