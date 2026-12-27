import argparse
import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

from adaptive_s2s.note_codec import NoteCodec
from adaptive_s2s.note_highlights import collect


def encode_json(obj):
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def validate_profile(profile):
    if (
        set(profile) != {"encoder", "projection", "min_gap_exclusive"}
        or not all(
            isinstance(profile[k], str) and re.fullmatch("[a-f0-9]{64}", profile[k])
            for k in ("encoder", "projection")
        )
        or type(profile["min_gap_exclusive"]) is not int
        or not 0 <= profile["min_gap_exclusive"] <= 254
    ):
        raise ValueError("Invalid word profile")


def check_words(text, words):
    if not isinstance(text, str) or "".join(text.split()) != "".join(
        "".join(w["text"].split()) for w in words
    ):
        raise ValueError("Transcript and word stream differ")
    previous = 0.0
    for word in words:
        if not previous <= word["start"] <= word["end"] or not math.isfinite(
            word["end"]
        ):
            raise ValueError("Out of order or invalid word timestamps")
        previous = word["start"]


def package(trace, codec, profile):
    if "focus" not in trace:
        raise ValueError("Voice note needs a word emphasis track")
    check_words(trace["text"], trace["words"])
    validate_profile(profile)
    payload = {"speech.s2n": codec.pack(trace), "decoder.s2b": codec.serialize()}
    manifest = {
        "version": 1,
        "profile": profile,
        "files": {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()},
    }
    return {**payload, "manifest.json": encode_json(manifest)}


def decode(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if manifest.get("version") != 1 or set(manifest.get("files", {})) != {
        "speech.s2n",
        "decoder.s2b",
    }:
        raise ValueError("Not a profiled voice note")
    profile = manifest["profile"]
    validate_profile(profile)
    payload = {}
    for key, sha in manifest["files"].items():
        data = (folder / key).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Changed note component {key}")
        payload[key] = data
    result = NoteCodec.load(payload["decoder.s2b"]).unpack(payload["speech.s2n"])
    check_words(result["text"], result["words"])
    return {
        k: result[k] for k in ("audio_ms", "text", "words", "delay_ms", "tick_ms")
    } | {
        "profile": profile,
        "highlights": collect(result, profile["min_gap_exclusive"]),
        **({"alerts": result["alerts"]} if "alerts" in result else {}),
    }


def save(folder, payload):
    if set(payload) != {"speech.s2n", "decoder.s2b", "manifest.json"}:
        raise ValueError("Unexpected note contents")
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        note = Path(tmp) / "note"
        note.mkdir()
        for key, data in payload.items():
            (note / key).write_bytes(data)
        (note / "words.json").write_bytes(encode_json(decode(note)))
        note.rename(folder)


def transcribe(pcm, options):
    if options.transcript:
        from adaptive_s2s.types import Transcript, Word

        obj = json.loads(options.transcript.read_bytes())
        check_words(obj["text"], obj["words"])
        words = [
            Word(w["text"], w["start"], w["end"], w.get("prob", 1.0))
            for w in obj["words"]
        ]
        return Transcript(obj["text"], words, source="locked")
    if options.bounded_asr:
        from adaptive_s2s.note_asr import NoteASR

        return NoteASR(options.asr).transcribe(pcm)
    from adaptive_s2s.asr import WhisperASR

    return WhisperASR(options.asr).transcribe(pcm)


def prepare_audio(path):
    import numpy as np
    import soundfile as sf
    import soxr

    samples, rate = sf.read(path, dtype="float32")
    pcm = samples if samples.ndim == 1 else samples.mean(axis=1)
    if not pcm.size or not np.isfinite(pcm).all():
        raise ValueError("Expected a nonempty finite recording")
    if rate != 16000:
        pcm = soxr.resample(pcm, rate, 16000)
        if not pcm.size or not np.isfinite(pcm).all():
            raise ValueError("Invalid recording after resampling")
    return pcm


def record(options):
    pcm = prepare_audio(options.audio)
    transcript = transcribe(pcm, options)
    return encode(pcm, transcript, options)


def encode(pcm, transcript, options):
    import numpy as np
    import torch

    if __package__:
        from .v6_tokens import AcousticUnits, AffectRuntime, encode_note
    else:
        from v6_tokens import AcousticUnits, AffectRuntime, encode_note

    from adaptive_s2s.focus_cue import FocusCue
    from adaptive_s2s.word_focus import encoder_digest

    torch.set_num_threads(1)
    cue = FocusCue.load(options.profile, options.encoder)
    runtime = AffectRuntime.load(options.encoder)
    units = runtime.units or AcousticUnits.load(options.encoder)
    if options.event_head is None:
        trace = encode_note(pcm, runtime, units, transcript, 32, "note", focus=cue.head)
    else:
        from adaptive_s2s.event_stream import EventProfile

        if __package__:
            from .v6_event_note import encode_note as with_events
        else:
            from v6_event_note import encode_note as with_events

        detector = EventProfile.load(options.event_head, options.encoder)
        trace = with_events(
            pcm, runtime, detector, transcript, chunk=32, focus=cue.head
        )
        if "focus" not in trace:
            cue.head.attach(trace, np.empty((0, cue.head.width), dtype=np.float32))
    profile = {
        "encoder": encoder_digest(options.encoder),
        "projection": hashlib.sha256(
            options.profile.with_name("focus.npz").read_bytes()
        ).hexdigest(),
        "min_gap_exclusive": cue.threshold,
    }
    return package(trace, NoteCodec.from_units(units), profile)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    reader = commands.add_parser("decode")
    reader.add_argument("folder", type=Path)
    prompt = commands.add_parser("prompt")
    prompt.add_argument("folder", type=Path)
    prompt.add_argument("--include-tone", action="store_true")
    evidence = commands.add_parser("evidence", help="Select timestamped quotes for a question")
    evidence.add_argument("folder", type=Path)
    evidence.add_argument("question")
    evidence.add_argument("--context", type=int, default=1024)
    evidence.add_argument("--budget", type=int, default=512)
    writer = commands.add_parser("encode")
    writer.add_argument("--event-head", type=Path)
    writer.add_argument("--bounded-asr", action="store_true")
    writer.add_argument("audio", type=Path)
    writer.add_argument("--out", type=Path, required=True)
    writer.add_argument("--encoder", type=Path, required=True)
    writer.add_argument("--profile", type=Path, required=True)
    mode = writer.add_mutually_exclusive_group()
    mode.add_argument("--asr", default="base.en")
    mode.add_argument("--transcript", type=Path)
    args = parser.parse_args()
    if args.action == "decode":
        print(encode_json(decode(args.folder)).decode("utf-8"), end="")
        return
    if args.action == "evidence":
        if __package__:
            from .v6_note_evidence import load_meter, select
        else:
            from v6_note_evidence import load_meter, select

        excerpts = select(
            decode(args.folder), args.question, load_meter(),
            context=args.context, budget=args.budget,
        )
        print(encode_json(excerpts).decode("utf-8"), end="")
        return
    if args.action == "prompt":
        from adaptive_s2s.voice_prompt import view

        print(
            encode_json(
                view(decode(args.folder), include_tone=args.include_tone)
            ).decode("utf-8"),
            end="",
        )
        return
    if args.transcript and args.bounded_asr:
        parser.error("Use a saved transcript or run ASR")
    if args.out.exists():
        parser.error("Output directory already exists")
    save(args.out, record(args))
    result = decode(args.out)
    print(
        len(result["words"]),
        "words",
        len(result["highlights"]),
        "highlights",
        args.out / "words.json",
    )


if __name__ == "__main__":
    main()
