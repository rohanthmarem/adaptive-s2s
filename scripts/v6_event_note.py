import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from adaptive_s2s.acoustic_tokens import TICK_MS
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.asr import WhisperASR
from adaptive_s2s.delivery_model import RATE, SAMPLES
from adaptive_s2s.event_stream import EventProfile, EventStream
from adaptive_s2s.note_codec import NoteCodec
from adaptive_s2s.types import Transcript


@torch.inference_mode()
def encode_note(audio, runtime, profile, transcript=None, chunk=1, *, focus=None):
    if (
        type(chunk) is not int
        or chunk < 1
        or audio.ndim != 1
        or not np.isfinite(audio).all()
    ):
        raise ValueError("Expected finite mono audio and a positive chunk size")
    transcript = transcript or Transcript("", [])
    words = transcript.words
    stream = EventStream(runtime, profile, bounded=True)
    size = chunk * SAMPLES
    stop = len(audio) // SAMPLES * SAMPLES
    for start in range(0, stop, size):
        stream.push(audio[start : min(start + size, stop)])
    result = stream.align([(w.text, w.start, w.end) for w in words])
    if result is None:
        units = runtime.units
        result = units.timeline(
            units.weight.new_empty((0, units.weight.size(1))), words
        )
        result["alerts"] = []
    for word, original in zip(result["words"], words, strict=True):
        word["prob"] = original.prob
    duration = len(audio) * 1000 / RATE
    result.update(
        text=transcript.text,
        sample_rate=RATE,
        audio_ms=duration,
        uncovered_tail_ms=duration - len(result["tokens"]) * TICK_MS,
        context={
            "stride_ms": stream.encoder.step * TICK_MS,
            "overlap_ms": stream.encoder.prior * TICK_MS,
            "acoustics": "continuous",
        },
    )
    if focus is not None and stream.segments:
        focus.attach(result, torch.cat(stream.segments, dim=1)[0].numpy())
    return result


def packet(trace, codec):
    raw = codec.pack(trace)
    table = codec.serialize()
    check = NoteCodec.load(table).unpack(raw)
    if check["alerts"] != trace["alerts"] or check["text"] != trace["text"]:
        raise ValueError("Evidence lost during round trip")
    return raw, table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio", type=Path)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--event-head", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--asr", default="base.en")
    p.add_argument("--no-asr", action="store_true")
    p.add_argument("--word-focus", type=Path)
    args = p.parse_args()
    if args.no_asr and args.word_focus:
        p.error("Word emphasis needs a transcript")
    paths = [args.out.with_suffix(ext) for ext in (".s2n", ".s2b", ".json")]
    for path in paths:
        if path.exists() or path.resolve() == args.audio.resolve():
            p.error(f"Output already exists: {path}")
    torch.set_num_threads(1)
    profile = EventProfile.load(args.event_head, args.encoder)
    runtime = AffectRuntime.load(args.encoder)
    codec = NoteCodec.from_units(runtime.units)
    head = None
    if args.word_focus:
        from adaptive_s2s.word_focus import WordFocus

        head = WordFocus.load(args.word_focus, args.encoder)
    wave, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(wave.mean(1))
    if rate != RATE:
        x = soxr.resample(x, rate, RATE)
    text = None if args.no_asr else WhisperASR(args.asr).transcribe(x)
    trace = encode_note(x, runtime, profile, text, chunk=32, focus=head)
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
