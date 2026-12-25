import json
from pathlib import Path

import numpy as np

from .acoustic import MIN_PAUSE_S, speech_mask
from .audio import load_audio, save_wav, to_16k
from .types import Transcript, to_dict

VERSION = "s2s.delivery/1"
CONVERSATION = "s2s.conversation/1"
RATE = 16000
HOP = 320
INTERVAL = HOP / RATE
MAX_FRAMES = 256
PITCH_BINS = 128


def _windows(audio):
    start = 0
    while len(audio) - start > MAX_FRAMES * HOP:
        frames = audio[start : start + MAX_FRAMES * HOP].reshape(MAX_FRAMES, HOP)
        power = np.mean(frames**2, axis=1)
        activity = np.convolve(power, np.ones(16), mode="valid")
        end = start + (int(activity[112:].argmin()) + 120) * HOP
        yield audio[start:end]
        start = end
    yield audio[start:]


def _contour(levels, pitch):
    energy = np.rint(levels).clip(-120, 0).astype(int) + 120
    steps = np.rint(24 * np.log2(np.maximum(1, pitch) / 40)).clip(0, PITCH_BINS - 1)
    return (energy * PITCH_BINS + steps.astype(int)).tolist()


def encode(audio, model, transcript: Transcript | None = None, replay=False):
    from .conversation_model import ConversationModel
    from .delivery_model import acoustic_frames

    if isinstance(model, ConversationModel):
        from .conversation import segments as make_segments

        segments = make_segments(audio, model)
        version = CONVERSATION
    else:
        segments = []
        for window in _windows(audio):
            features, db, pitch = acoustic_frames(window)
            segments.append({"ids": model.tokenize(features), "contour": _contour(db, pitch)})
        version = VERSION
    packet = {
        "format": version,
        "model_sha256": model.fingerprint,
        "samples_16k": len(audio),
        "segments": segments,
        "transcript": to_dict(transcript) if transcript is not None else None,
    }
    if replay:
        from .delivery_replay import encode_replay

        packet["replay"] = encode_replay(audio)
    return packet


def _codes(value, size):
    return (
        isinstance(value, list)
        and 0 < len(value) <= MAX_FRAMES
        and all(type(i) is int and 0 <= i < size for i in value)
    )


def _validate(packet, model):
    from .conversation_model import ConversationModel
    from .delivery_model import STEPS, VOCAB

    expected = CONVERSATION if isinstance(model, ConversationModel) else VERSION
    if not isinstance(packet, dict) or packet.get("format") != expected:
        raise ValueError("Unsupported delivery format")
    if packet.get("model_sha256") != model.fingerprint:
        raise ValueError("Use the same delivery checkpoint for encoding and decoding")
    samples = packet.get("samples_16k")
    if type(samples) is not int or samples <= 0 or not isinstance(packet.get("segments"), list):
        raise ValueError("Invalid packet duration or segments")
    count = 0
    for index, segment in enumerate(packet["segments"]):
        if not isinstance(segment, dict) or not _codes(segment.get("ids"), VOCAB):
            raise ValueError("Invalid delivery IDs")
        if not _codes(segment.get("contour"), 121 * PITCH_BINS):
            raise ValueError("Invalid contour")
        size = len(segment["contour"])
        if expected == CONVERSATION and index < len(packet["segments"]) - 1 and size != MAX_FRAMES:
            raise ValueError("Invalid conversation window")
        if len(segment["ids"]) != (size + STEPS - 1) // STEPS:
            raise ValueError("Inconsistent delivery and contour lengths")
        count += size
    if count != (samples + HOP - 1) // HOP:
        raise ValueError("Token count does not match duration")
    transcript = packet.get("transcript")
    if transcript is None:
        return
    if (
        not isinstance(transcript, dict)
        or not {"text", "words"} <= transcript.keys()
        or not isinstance(transcript["text"], str)
        or not isinstance(transcript["words"], list)
    ):
        raise ValueError("Invalid transcript")
    for word in transcript["words"]:
        if not isinstance(word, dict) or not isinstance(word.get("text"), str) or not word["text"].strip():
            raise ValueError("Invalid word")
        start, end = word.get("start"), word.get("end")
        if (
            type(start) not in (int, float)
            or type(end) not in (int, float)
            or not 0 <= start <= end <= samples / RATE + 1e-6
        ):
            raise ValueError("Invalid word times")


def _time(index, duration):
    return min(round(index * INTERVAL, 3), duration)


def _pauses(mask):
    transitions = np.diff(np.r_[False, mask, False].astype(int))
    onsets = np.flatnonzero(transitions == 1)
    offsets = np.flatnonzero(transitions == -1)
    return [
        {"start": round(start * INTERVAL, 3), "end": round(end * INTERVAL, 3)}
        for start, end in zip(offsets[:-1], onsets[1:])
        if (end - start) * INTERVAL >= MIN_PAUSE_S
    ]


def _word_reading(word, levels, pitch):
    start = int(word["start"] / INTERVAL)
    end = int(np.ceil(word["end"] / INTERVAL))
    region = pitch[start:end]
    voiced = region[region > 0]
    return {
        **word,
        "pitch_hz": round(float(np.median(voiced)), 1) if voiced.size else None,
        "level_dbfs_p90": round(float(np.percentile(levels[start:end], 90)), 1) if end > start else None,
    }


def decode(packet, model, *, spans=None):
    _validate(packet, model)
    if spans and not hasattr(model, "unit_head"):
        raise ValueError("Phrase scores require a packet encoded with the joint conversation checkpoint")
    duration = packet["samples_16k"] / RATE
    contour = np.concatenate([s["contour"] for s in packet["segments"]])
    levels, steps = np.divmod(contour, PITCH_BINS)
    levels -= 120
    pitch = np.where(steps > 0, 40 * 2 ** (steps / 24), 0)
    timeline = []
    masks = []
    offset = 0
    for segment in packet["segments"]:
        end = offset + len(segment["contour"])
        mask = speech_mask(levels[offset:end])
        masks.append(mask)
        if packet["format"] == CONVERSATION:
            offset = end
            continue
        voiced = mask & (pitch[offset:end] > 0)
        scores = model.predict(segment["ids"]) if voiced.sum() >= 10 else {}
        best = max(scores, key=scores.get) if scores else None
        timeline.append(
            {
                "start": _time(offset, duration),
                "end": _time(end, duration),
                "perceived_tone": scores,
                "majority_prediction": best if best and scores[best] > 0.5 else None,
            }
        )
        offset = end
    transcript = packet.get("transcript") or {}
    result = {
        "duration_s": duration,
        "text": transcript.get("text"),
        "words": [_word_reading(word, levels, pitch) for word in transcript.get("words", [])],
        "pauses": _pauses(np.concatenate(masks)),
    }
    if packet["format"] == CONVERSATION:
        from .conversation import events

        result["events"] = events(packet["segments"], model, duration)
        if hasattr(model, "unit_head"):
            from .conversation_units import phrase_scores

            result["phrases"] = phrase_scores(model, packet["segments"], result["words"], duration, spans)
    else:
        result["windows"] = timeline
    return result


def run(args):
    try:
        from .delivery_model import DEFAULT_MODEL, load_model
    except ImportError as exc:
        raise RuntimeError("Install the delivery extra to use this command") from exc

    packet = json.loads(args.input.read_text()) if args.command == "decode" else None
    joint = getattr(args, "joint", False)
    conversation = (
        joint
        or getattr(args, "conversation", False)
        or (isinstance(packet, dict) and packet.get("format") == CONVERSATION)
    )
    if conversation:
        from .conversation_model import JOINT_MODEL, checkpoint_for, load_conversation

        path = args.model or (JOINT_MODEL if joint else checkpoint_for(packet))
        loader = load_conversation
        recipe = "scripts/prepare_conversation.py, scripts/prepare_wavlm.py and scripts/train_conversation.py --frontend wavlm --variants scratch --out out/conversation/wavlm-42"
    else:
        path = args.model or DEFAULT_MODEL
        loader = load_model
        recipe = "scripts/prepare_delivery.py and scripts/train_delivery.py"
    if not path.is_file():
        if joint:
            recipe = "scripts/prepare_conversation.py, scripts/prepare_wavlm.py, scripts/prepare_sbc.py and scripts/train_joint.py"
        raise ValueError(f"Missing {path}. Run {recipe} first")
    outputs = [args.out] + ([args.wav] if getattr(args, "wav", None) else [])
    for output in (getattr(args, "agent_input", None), getattr(args, "annotated_text", None)):
        if output:
            if not conversation:
                raise ValueError("Agent cues require a conversation packet")
            outputs.append(output)
    if len({p.resolve() for p in [args.input, path, *outputs]}) != len(outputs) + 2:
        raise ValueError("Input, model and output paths must differ")
    model = loader(path)
    if joint and not hasattr(model, "unit_head"):
        raise ValueError("--joint requires a joint conversation checkpoint")
    if args.command == "encode":
        from .delivery_words import refine_times, transcribe_turbo, transcribe_words

        audio = to_16k(*load_audio(args.input))
        recognize = transcribe_turbo if args.mlx_turbo or args.mlx_turbo_ctc else transcribe_words
        transcript = None if args.no_asr else recognize(audio)
        if args.mlx_turbo_ctc:
            transcript = refine_times(audio, transcript)
        result = encode(audio, model, transcript, args.replay)
    else:
        result = decode(packet, model, spans=args.span)
        if args.annotated_text:
            from .conversation import annotated_text

            annotated = annotated_text(result)
        if args.wav:
            from .delivery_replay import SAMPLE_RATE, decode_replay

            if "replay" not in packet:
                raise ValueError("Audio reconstruction requires encoding with --replay")
            replay = packet["replay"]
            if (
                not isinstance(replay, dict)
                or replay.get("samples_24k") != (3 * packet["samples_16k"] + 1) // 2
            ):
                raise ValueError("Replay and delivery lengths differ")
            save_wav(args.wav, decode_replay(replay), SAMPLE_RATE)
    if getattr(args, "annotated_text", None):
        args.annotated_text.parent.mkdir(parents=True, exist_ok=True)
        args.annotated_text.write_text(annotated + "\n")
    if getattr(args, "agent_input", None):
        from .conversation import agent_input

        args.agent_input.parent.mkdir(parents=True, exist_ok=True)
        args.agent_input.write_text(
            json.dumps(agent_input(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(args.out)
    return 0


def register(subparsers):
    for name, help_text in (("encode", "Tokenize a recording"), ("decode", "Read a delivery token packet")):
        parser = subparsers.add_parser(name, help=help_text)
        parser.add_argument("input", type=Path)
        parser.add_argument("--model", type=Path)
        parser.add_argument("-o", "--out", type=Path, required=True)
        if name == "encode":
            modes = parser.add_mutually_exclusive_group()
            modes.add_argument(
                "--conversation", action="store_true", help="Use the conversational event tokenizer"
            )
            modes.add_argument(
                "--joint",
                action="store_true",
                help="Decode both timed events and phrase-level delivery from the same IDs",
            )
            words = parser.add_mutually_exclusive_group()
            words.add_argument("--no-asr", action="store_true", help="Omit English words and timestamps")
            words.add_argument(
                "--mlx-turbo",
                action="store_true",
                help="Use speech detection and Whisper large-v3-turbo on Apple Silicon for English timing",
            )
            words.add_argument(
                "--mlx-turbo-ctc",
                action="store_true",
                help="Use the same MLX recognizer with a second pass for precise word timing",
            )
            parser.add_argument(
                "--replay", action="store_true", help="Include recoverable voice using Mimi"
            )
        else:
            parser.add_argument(
                "--span",
                type=float,
                nargs=2,
                metavar=("START", "END"),
                action="append",
                help="Score specific 0.24 to 5.12 second spans with the joint model",
            )
            parser.add_argument(
                "--annotated-text", type=Path, help="Write a transcript with brief inline delivery cues"
            )
            parser.add_argument(
                "--agent-input", type=Path, help="Write transcript and timed cues for a text-only agent"
            )
            parser.add_argument(
                "--wav", type=Path, help="Reconstruct audio from a packet with replay codes"
            )
        parser.set_defaults(func=run)
