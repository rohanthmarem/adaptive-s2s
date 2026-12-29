import argparse
import json
import math
from pathlib import Path

from scripts import v6_dialogue_smoke as audio
from scripts.v6_cache import digest

BASE = Path("experiments/encoder_v6")
CALLS = Path("out/encoder_v6/replies/native/calls")
FIXED = (
    "arm",
    "heard",
    "answer",
    "pcm",
    "input_samples",
    "ignored_tail_samples",
    "start",
    "generated_count",
    "prompt_tokens",
    "audio_tokens",
    "bridge_sha",
)
CAPTURE = "887dcdd985659472bcf38bf1ae3421c2e2aa82ad"
EARLIER = "e19518715f1ff500c9febcb7887e1bbbd0fabfb2"


def slot_count(samples):
    if type(samples) is not int or samples < 1280:
        raise ValueError("Expected at least one complete tick")
    return (samples // 1280 + 3) // 4


def parity(stream, replay):
    if (
        stream["origin"] != "stream"
        or replay["origin"] != "replay"
        or any(stream[k] != replay[k] for k in ("encoder", "backend", "scenario", "fallback"))
        or len(stream["turns"]) != 3
        or len(replay["turns"]) != 3
    ):
        raise ValueError("Expected the same three inputs on both paths")
    for live, cached in zip(stream["turns"], replay["turns"], strict=True):
        if any(live[k] != cached[k] for k in FIXED):
            raise ValueError("Streaming changed model inputs, answers or playback")
    return len(stream["turns"])


def capture(encoder, expected, name, fallback="whisper"):
    from scripts.v6_native_code_live import NATIVE

    path = CALLS / f"mr_{encoder}_{name}"
    model, timeline, wav = (path / p for p in ("model.json", "turns.json", "turns.wav"))
    report, log = [json.loads(p.read_bytes()) for p in (model, timeline)]
    events, history = log["events"], log["history"]
    endpoints = [e for e in events if e["type"] == "endpoint"]
    barge = name not in ("live", "replayed")
    replay = name == "replayed"
    origin = "replay" if replay else "stream"
    earlier = "fallback" not in report
    if (
        report["encoder"] != encoder
        or report["backend"] != "mlx"
        or report["asr"] != "stream"
        or report["control"] != "audio"
        or report["replay"] is not replay
        or earlier != (not barge and encoder == "small")
        or report.get("fallback", "whisper") != fallback
        or log["latency"] != report["latency"]
        or log["latency"]["streaming_asr"] != {"ok": 3}
        or len(endpoints) != 3
        or (not barge and events != endpoints)
        or [item["role"] for item in history] != ["user", "assistant"] * 3
        or any(item["cue_suffix"] for item in history)
        or (history[1]["text"].endswith("—") != barge)
    ):
        raise ValueError(f"Unexpected recorded call or recognition {name}")
    edges = audio.split_samples(endpoints)
    sounds = audio.segments(wav, edges)
    if encoder in NATIVE:
        from inkling_duplex.affect_tokens import SLOTS
    turns = []
    for i, (event, r, s, delay, last, chunk) in enumerate(
        zip(
            endpoints,
            report["requests"],
            log["streaming_turns"],
            log["endpoint_to_audio_s"],
            log["last_voice_to_audio_s"],
            sounds,
            strict=True,
        )
    ):
        user, answer = history[2 * i : 2 * i + 2]
        if not (
            r["tick_source"] == origin
            and r["backend"] == "mlx"
            and r["control"] == "audio"
            and r["arm"] == encoder
            and r["bridge_sha"] == expected
            and r["status"] == "spoken_candidate"
            and r["limited"] is False
            and r["generated_count"] > 0
            and r["prompt_tokens"] > r["audio_tokens"]
            and r["input_samples"] == s["received"] == s["consumed"]
            and r["ignored_tail_samples"] == s["received"] % 1280
            and r["audio_tokens"] == (SLOTS if encoder in NATIVE else slot_count(s["received"]))
            and s["status"] == "ok"
            and not s["error"]
            and user["text"] == event["heard"]
            and user["text"].strip()
            and answer["text"].strip()
            and 0 < delay <= last
            and math.isfinite(last)
            and abs(event["t"] + delay - (edges[i] + chunk["leading"]) / audio.RATE) <= 0.0325
        ):
            raise ValueError(f"Unverified request {name} {i}")
        turns.append(
            {
                **{k: r[k] for k in FIXED if k in r},
                "start": s["start_sample"],
                "heard": user["text"],
                "answer": answer["text"],
                "pcm": chunk["sha256"],
                "samples": chunk["samples"],
                "first_audio_s": delay,
                "last_voice_to_audio_s": last,
            }
        )
    return {
        "encoder": encoder,
        "backend": "mlx",
        "origin": origin,
        "fallback": fallback,
        "capture_blob": EARLIER if earlier else CAPTURE,
        "scenario": "barge" if barge else "spaced",
        "turns": turns,
        "interruption": audio.interruption(events, edges[1], sounds[0]) if barge else None,
        "inputs": {str(p): digest(p) for p in (model, timeline, wav)},
    }


def check(encoder):
    plan = BASE / "reply_stream_plan.json"
    target = json.loads(plan.read_bytes())["models"][encoder]
    path = BASE / target["source"]
    weights = json.loads(path.read_bytes())
    if weights["job"] != target["job"]:
        raise ValueError("Unexpected decoder training run")
    checkpoint = weights["outputs"][target["arm"] + ".pt"]
    inputs = [audio.assemble(False)]
    live = capture(encoder, checkpoint, "live")
    replay = capture(encoder, checkpoint, "replayed")
    compared = parity(live, replay)
    interruptions = {}
    differences = {}
    if encoder == "small":
        inputs.append(audio.assemble(True))
        for fallback, name in (("whisper", "whisper"), ("moonshine", "moon"), ("single", "single")):
            current = capture(encoder, checkpoint, name, fallback)
            if fallback != "whisper":
                differences[fallback] = audio.pair_cut(interruptions["whisper"], current)
            interruptions[fallback] = current
    return {
        "scope": "three_unrelated_acted_readings_wiring_only",
        "encoder": encoder,
        "model": target,
        "checksum": checkpoint,
        "inputs": inputs,
        "files": {str(p): digest(p) for p in (path, plan, Path(__file__), Path(audio.__file__))},
        "stream": live,
        "replay": replay,
        "equal_turns": compared,
        "interruption": interruptions,
        "last_active_delta_from_whisper_s": differences,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", choices=("small", "ordered"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    receipt = BASE / f"reply_stream_call_{args.encoder}.json"
    result = check(args.encoder)
    if args.verify:
        if json.loads(receipt.read_bytes()) != result:
            raise ValueError("Recorded call evidence changed")
    else:
        from scripts.v6_nv_hold import write_once

        write_once(receipt, result)
    print(args.encoder, result["equal_turns"], result["last_active_delta_from_whisper_s"])
