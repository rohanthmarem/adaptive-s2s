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
from adaptive_s2s.note_codec import NoteCodec
from adaptive_s2s.rolling_affect import RollingAffect
from adaptive_s2s.word_focus import WordFocus


@torch.inference_mode()
def tokenize(audio, path, transcript=None, chunk=1, context="turn"):
    runtime = AffectRuntime.load(path)
    units = runtime.units or AcousticUnits.load(path)
    return encode_note(audio, runtime, units, transcript, chunk, context)


@torch.inference_mode()
def encode_note(audio, runtime, units, transcript, chunk, context, *, focus=None):
    result, hidden = note_states(audio, runtime, units, transcript, chunk, context)
    if focus is not None:
        focus.attach(result, hidden.numpy())
    return result


@torch.inference_mode()
def note_states(audio, runtime, units, transcript, chunk, context):
    if context not in ("turn", "rolling", "note"):
        raise ValueError("Expected turn, rolling or note context")
    if chunk <= 0:
        raise ValueError("A chunk must contain at least one tick")
    stream = runtime.stream() if context == "turn" else RollingAffect(runtime, 32 if context == "note" else 16)
    n = len(audio) // SAMPLES
    for start in range(0, n, chunk):
        stream.push(audio[start * SAMPLES : min(start + chunk, n) * SAMPLES])
    words = transcript.words if transcript else []
    if isinstance(stream, RollingAffect):
        timeline, hidden = stream.timeline_states(words, units)
    else:
        hidden = torch.cat(stream.segments, dim=1)[0] if n else torch.empty(0, units.weight.size(1))
        timeline = runtime.timeline(hidden, words, units)
    for word, original in zip(timeline["words"], words, strict=True):
        word["prob"] = original.prob
    result = {
        **timeline,
        "sample_rate": RATE,
        "audio_ms": len(audio) * 1000 / RATE,
        "uncovered_tail_ms": len(audio) * 1000 / RATE - len(timeline["tokens"]) * TICK_MS,
        "text": transcript.text if transcript else None,
    }
    return result, hidden


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asr")
    parser.add_argument("--align-ctc", action="store_true",
                        help="Refine English ASR timing with the optional Wav2Vec2 model after recording")
    parser.add_argument("--word-focus", type=Path, help="Score word emphasis after completing transcription")
    parser.add_argument("--context", choices=["turn", "rolling", "note"], default="note",
                        help="note resets every 2.56 s with 1.28 s overlap, rolling every 1.28 s, turn retains all history")
    parser.add_argument("--pack", type=Path, help="Write ASR words and four aligned byte streams to an S2N file")
    args = parser.parse_args()
    if args.align_ctc and not args.asr:
        parser.error("CTC time alignment requires --asr")
    if args.word_focus and not args.asr:
        parser.error("Word emphasis requires a transcript from --asr")
    if args.audio.resolve() == args.out.resolve():
        parser.error("Keep the source recording separate from the JSON output")
    if args.pack:
        table = args.pack.with_suffix(".s2b")
        outputs = [path.resolve() for path in (args.out, args.pack, table)]
        if len(set(outputs)) != 3 or args.audio.resolve() in outputs:
            parser.error("Audio, JSON, packet and decoder table require separate paths")
    if args.word_focus and (args.word_focus.resolve() == args.out.resolve()
                            or (args.pack and args.word_focus.resolve() in outputs)):
        parser.error("Keep the word projection separate from all outputs")
    torch.set_num_threads(1)
    head = WordFocus.load(args.word_focus, args.encoder) if args.word_focus else None
    wave, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(wave.mean(1))
    if rate != RATE:
        x = soxr.resample(x, rate, RATE)
    text = WhisperASR(args.asr).transcribe(x) if args.asr else None
    if args.align_ctc:
        from v6_note_alignment import PronouncedFocus, align

        text = align(x, text)
        if head is not None:
            head = PronouncedFocus(head)
    runtime = AffectRuntime.load(args.encoder)
    vocabulary = runtime.units or AcousticUnits.load(args.encoder)
    if args.pack:
        codec = NoteCodec.from_units(vocabulary)
    result = encode_note(x, runtime, vocabulary, text, 1, args.context, focus=head)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.pack:
        packet, book = codec.pack(result), codec.serialize()
        args.pack.parent.mkdir(parents=True, exist_ok=True)
        args.pack.write_bytes(packet)
        table.write_bytes(book)
        print(len(packet), "bytes including words,", len(book), "bytes reusable decoder", table)
    print(len(result["tokens"]), "token pairs", len(result["words"]), "words", result["uncovered_tail_ms"], "ms tail")
