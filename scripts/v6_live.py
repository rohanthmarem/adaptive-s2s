import argparse
import json
import os
import re
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from phase5_dataset import verify_ranking_clips
from v6_gap_live import TARGETS, AcousticDeadline

from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer
from inkling_duplex.engine import Settings
from inkling_duplex.live import INPUT_RATE, FileSource, LiveComponents, converse
from inkling_duplex.llm import Inkling, StreamStats
from inkling_duplex.speech import (
    EnergyVoiceActivity,
    KokoroOnnxVoice,
    SileroStream,
    StaticTurnEnd,
    WhisperWordRecognizer,
)


class PinnedTurnEnd:
    def __init__(self):
        from v6_turns import smart_turn

        self.run = smart_turn()

    def probability(self, audio16):
        return self.run(audio16)[0]


class TimedInkling:
    def __init__(self, client):
        self.client = client
        self.streams = []

    def prime(self, *args):
        return self.client.prime(*args)

    def stream(self, prompt, stats=None):
        info = stats if stats is not None else StreamStats()
        record = {"prompt": prompt, "complete": False}
        self.streams.append(record)
        try:
            yield from self.client.stream(prompt, info)
            record["complete"] = True
        finally:
            record.update(asdict(info))


class StyledVoice:
    def __init__(self, voice):
        self.base = voice
        self.calls = []
        self.cancel = self.base.cancel

    def warm(self):
        self.base.warm()

    def synthesize(self, text, style=None):
        start = time.perf_counter()
        samples = self.base.synthesize(text, style=style)
        self.calls.append(
            {
                "text": text,
                "style": asdict(style) if style else None,
                "samples": len(samples),
                "seconds": time.perf_counter() - start,
            }
        )
        return samples


def audio_latency(path, endpoint):
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Invalid live output")
    signal = np.flatnonzero(np.abs(audio) > 0.001)
    return float(signal[0] / rate - endpoint) if len(signal) else None


def measure(summary, log, llm, voice):
    user = [t for t in summary["history"] if t["role"] == "user"]
    assistant = [t for t in summary["history"] if t["role"] == "assistant"]
    endpoints = [
        event
        for event in summary["events"]
        if event["type"] == "endpoint" and event.get("heard")
    ]
    ticks = [r["seconds"] for r in summary["timings"] if r["kind"] == "affect"]
    first = (
        audio_latency(log.with_suffix(".wav"), endpoints[0]["t"]) if endpoints else None
    )
    spoken = [a["text"] for a in assistant if a["text"].strip()]
    ok = first is not None and first >= 0 and len(user) > 0 and bool(spoken)
    if any(
        "<|" in text
        or re.search(
            r"\b(?:hesitation|urgency|tone|evidence|heard|emphasis)\s*=",
            text,
            re.IGNORECASE,
        )
        for text in spoken + [call.get("text", "") for call in voice.calls]
    ):
        ok = False
    event_suffixes = [
        t["cue_suffix"]
        for t in user
        if re.search(
            r"\bheard=(?:filled_pause|laugh)@(?:w\d+|\d+ms)\b",
            t.get("cue_suffix", "").rsplit('"', 1)[-1],
        )
    ]
    checks = [e["check"]["action"] for e in endpoints if "check" in e]
    tokens = [
        t for e in endpoints for t in e.get("acoustic_units", {}).get("tokens", [])
    ]
    fired = [
        (e, alert)
        for e in endpoints
        for alert in e.get("acoustic_units", {}).get("alerts", [])
        if alert["event"] == "filled_pause"
    ]
    delivered = [
        round(e["audio_start_sample"] * 1000 / INPUT_RATE)
        + (a["start_ms"] + a["end_ms"]) // 2
        for e, a in fired
    ]
    stage_ms = {}
    for record in summary["timings"]:
        key = record["kind"]
        stage_ms[key] = stage_ms.get(key, 0.0) + 1000 * record["seconds"]
    queued = summary["endpoint_to_audio_s"]
    since_voice = summary.get("last_voice_to_audio_s", [])
    onset = None
    if first is not None and len(endpoints) == len(queued) == len(since_voice) == 1:
        onset = first + since_voice[0] - queued[0]
    return {
        "valid": ok,
        "users": len(user),
        "prompts": len(llm.streams),
        "replies": len(spoken),
        "earliest_pcm_after_last_voice_s": onset,
        "check_actions": checks,
        "decisions": [e["decision"] for e in endpoints if "decision" in e],
        "checks": len(checks),
        "token_pairs": len(tokens),
        "event_bytes": sum("event_id" in t for t in tokens),
        "word_scores": sum(
            "focus_id" in w
            for e in endpoints
            for w in e.get("acoustic_units", {}).get("words", [])
        ),
        "word_timing": [
            e.get("acoustic_units", {}).get("focus", {}).get("timing")
            for e in endpoints
        ],
        "alerts": sum(
            len(e.get("acoustic_units", {}).get("alerts", [])) for e in endpoints
        ),
        "delivered_ms": delivered,
        "event_cues": len(event_suffixes),
        "event_prompts": sum(
            any(suffix in stream.get("prompt", "") for stream in llm.streams)
            for suffix in event_suffixes
        ),
        "word_cues": sum(" emphasis=w" in t.get("cue_suffix", "") for t in user),
        "word_affects": sum(
            "affect" in w
            for e in endpoints
            for w in e.get("acoustic_units", {}).get("words", [])
        ),
        "scored_pairs": sum("event_scores" in t for t in tokens),
        "word_aligned_pairs": sum(t["word_index"] is not None for t in tokens),
        "stage_ms": stage_ms,
        "styles": sum(c["style"] is not None for c in voice.calls),
        "affect_calls": len(ticks),
        "affect_ms_total": sum(ticks) * 1000,
        "audio_after_endpoint_s": first,
        "queued_after_endpoint_s": summary["endpoint_to_audio_s"],
        "first_token_s": [
            s["first_token_s"] for s in llm.streams if "first_token_s" in s
        ],
        "finished_streams": sum(s["complete"] for s in llm.streams),
        "cue_suffixes": [t["cue_suffix"] for t in user],
        "status": "heard" if ok else "missing_or_invalid",
    }


REPLAY_POLICIES = {
    "v5": "raw",
    "v6": "raw",
    "local": "raw",
    "segmented": "raw",
    "recent": "raw",
    "focus": "raw",
    "aligned-focus": "raw",
    "events": "raw",
    "recent-events": "raw",
    "bundle": "guarded",
    "separate": "separate",
    "guarded": "guarded",
    "policy": "policy",
    "planner": "planner",
    "planner-text": "planner-text",
    "preview": "policy",
    "reasoning": "policy",
    "grounding": "policy",
    "check-hidden": "check-hidden",
    "check-text": "check-text",
    "check-contour": "check-contour",
}


SMART_END = ("smart", "confirm", "smart-calibrated")
ENDPOINTS = {
    **{k: {"end_silence_s": 0.224, "max_silence_s": 3.04} for k in TARGETS},
    "smart": {"end_silence_s": 0.2},
    "smart-calibrated": {"end_silence_s": 0.224, "max_silence_s": 1.248},
    "energy": {"end_silence_s": 0.55},
    "fixed608": {"end_silence_s": 0.608},
    "confirm": {
        "end_silence_s": 0.2,
        "statement_silence_s": 0.608,
        "question_silence_s": 0.608,
        "speculate": True,
    },
}


STREAM_MODES = ("gamma_text", "gamma_native")


def streaming_options(args):
    mode = getattr(args, "streaming_asr", None)
    if mode is None:
        return {}
    if mode not in STREAM_MODES:
        raise ValueError("Unknown streaming ASR mode")
    if not args.word_timing:
        raise ValueError("Streaming ASR requires --word-timing for word alignment")
    import decode_live_asr_assets

    decode_live_asr_assets.verify()
    return {
        "bundle": args.encoder,
        "head_path": args.word_timing,
        "native_times": mode == "gamma_native",
    }


def streaming_arguments(config):
    if not config:
        return {}
    from decode_live_asr_gamma.pipeline import StreamingASR

    from inkling_duplex.streaming_asr import StreamingAdapter

    return {"streaming_asr": StreamingAdapter(StreamingASR.load(**config))}


def options_for(args, arm):
    streaming = getattr(args, "streaming_asr", None)
    if streaming and arm == "v5":
        raise ValueError("The v5 baseline cannot use gamma word alignment")
    if args.endpoint not in ENDPOINTS:
        raise ValueError("Unknown endpoint")
    if args.endpoint in TARGETS and arm == "v5":
        raise ValueError("Continuous endpoint needs the gamma232 graph")
    if arm not in REPLAY_POLICIES:
        raise ValueError("Unrecognized live replay arm")
    bundle = arm in ("bundle", "separate")
    wants_events = bundle or arm in ("events", "recent-events")
    wants_focus = bundle or arm in ("focus", "aligned-focus")
    if wants_events and not args.event_head:
        raise ValueError("An event profile is required")
    if wants_focus and not args.word_focus:
        raise ValueError("The focus arm needs the calibrated word gate")
    if arm == "aligned-focus" and not args.word_timing:
        raise ValueError("The aligned focus arm needs a timing projection")
    if arm == "check-hidden" and not args.check_head:
        raise ValueError("A bound planner is required for the hidden check")
    return {
        "use_prosody": True,
        "affect_encoder": None if arm == "v5" else str(args.encoder),
        "reply_policy": REPLAY_POLICIES[arm],
        "preview_speech": arm == "preview",
        "use_reasoning": bundle or arm == "reasoning",
        "use_grounding": arm == "grounding",
        "join_unspoken": getattr(args, "join_unspoken", False),
        "local_affect": arm == "local",
        "segmented_affect": arm == "segmented",
        "recent_affect": bundle or arm in ("recent", "recent-events"),
        "event_head": str(args.event_head) if wants_events else None,
        "word_focus": str(args.word_focus) if wants_focus else None,
        "word_timing": str(args.word_timing)
        if (bundle or arm == "aligned-focus") and args.word_timing and not streaming
        else None,
        "planner_checkpoint": str(args.check_head) if arm == "check-hidden" else None,
        **ENDPOINTS[args.endpoint],
    }


@contextmanager
def deadline_for(endpoint, vad, turn, prosody):
    if endpoint in TARGETS:
        yield AcousticDeadline.bind(vad, prosody.affect, endpoint)
    elif endpoint == "smart-calibrated":
        from reasoning_gap_smart_live import SmartDeadline

        gate = SmartDeadline.bind(vad, turn)
        try:
            yield gate
        finally:
            gate.close(wait=True)
    else:
        yield None


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    if len(set(args.arms)) != len(args.arms):
        raise ValueError("Duplicate arms would overwrite the matched audio")
    profiles = {arm: options_for(args, arm) for arm in args.arms}
    stream_config = streaming_options(args)
    if args.panel == "pauses":
        from v6_pause_pairs import materialize

        if args.limit is not None:
            raise ValueError("The pause panel needs each complete pair")
        clips = materialize(args.out)
    else:
        clips = verify_ranking_clips()[: args.limit or 4]
    turn = PinnedTurnEnd() if args.endpoint in SMART_END else StaticTurnEnd()
    voice = KokoroOnnxVoice(voice="af_heart", speed=1.0)
    recognizer = WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    llm = Inkling(
        args.url,
        slot=0,
        max_tokens=args.max_tokens,
        temperature=0.0,
        lora=[{"id": 0, "scale": 1.0}],
        append_prefill=args.append_prefill,
    )
    recognizer.words(np.zeros(16000, np.float32))
    voice.warm()
    results = []
    for i, clip in enumerate(clips):
        for arm in args.arms if i % 2 == 0 else reversed(args.arms):
            settings = Settings(**profiles[arm])
            path = settings.affect_encoder
            timed, styled = TimedInkling(llm), StyledVoice(voice)
            vad = SileroStream() if args.endpoint != "energy" else EnergyVoiceActivity()
            prosody = CausalProsodyAnalyzer.from_checkpoint(affect_path=path)
            with deadline_for(args.endpoint, vad, turn, prosody) as gate:
                components = LiveComponents(
                    recognizer,
                    gate or vad,
                    None if gate else turn,
                    styled,
                    timed,
                    prosody=prosody,
                    deadline=gate.deadline if gate else None,
                )
                log = args.out / f"{arm}_{i}.json"
                summary = converse(
                    FileSource(Path(clip["path"]), tail_s=args.tail),
                    settings,
                    args.url,
                    log,
                    components,
                    **streaming_arguments(stream_config),
                )
            result = measure(summary, log, timed, styled)
            metadata = {
                "endpoint": args.endpoint,
                "append_prefill": args.append_prefill,
                "model_id": args.model_id,
                "encoding": str(path) if path else None,
                "synthesis": os.environ.get("INKLING_KOKORO_CPU", "default"),
                "settings": asdict(settings),
            }
            if gate:
                metadata["adaptive"] = gate.report()
            if stream_config:
                metadata["streaming_asr"] = args.streaming_asr
                metadata["asr_alignment"] = str(stream_config["head_path"])
                result["streaming_asr"] = args.streaming_asr
                result["streaming_counts"] = summary["latency"]["streaming_asr"]
                result["offline_calls"] = summary["latency"]["asr_calls"]
            log.with_suffix(".trace.json").write_text(
                json.dumps(
                    metadata
                    | {"streams": timed.streams, "synthesis_calls": styled.calls},
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            result.update(
                arm=arm,
                source=clip["corpus"],
                rank=clip["rank_probe"],
                id=clip["sentence_code"],
                endpoint=args.endpoint,
                append_prefill=args.append_prefill,
            )
            results.append(result)
            (args.out / "replay.json").write_text(
                json.dumps(results, indent=2, allow_nan=False) + "\n"
            )
            print(
                arm,
                result["id"],
                result["valid"],
                result["affect_calls"],
                result["audio_after_endpoint_s"],
                flush=True,
            )
    llm.client.close()
    if args.panel == "pauses":
        from v6_pause_pairs import tally

        outcomes = {
            arm: tally(clips, [r for r in results if r["arm"] == arm])
            for arm in args.arms
        }
        (args.out / "delivery.json").write_text(
            json.dumps(outcomes, indent=2, allow_nan=False) + "\n"
        )
    if not all(
        r["valid"] and r["styles"] and (r["arm"] == "v5" or r["affect_calls"])
        for r in results
    ):
        raise RuntimeError(
            "Some live turns lacked styled speech, streamed encoding or valid PCM"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8091")
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--max-tokens", type=int, default=56)
    parser.add_argument("--panel", choices=["ranking", "pauses"], default="ranking")
    parser.add_argument("--limit", type=int, choices=range(1, 5))
    parser.add_argument("--tail", type=float, default=17.0)
    parser.add_argument("--check-head", type=Path)
    parser.add_argument("--word-focus", type=Path)
    parser.add_argument("--word-timing", type=Path)
    parser.add_argument("--streaming-asr", choices=STREAM_MODES)
    parser.add_argument("--event-head", type=Path)
    parser.add_argument("--endpoint", choices=tuple(ENDPOINTS), default="energy")
    parser.add_argument("--append-prefill", action="store_true")
    parser.add_argument("--join-unspoken", action="store_true")
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=list(REPLAY_POLICIES),
        default=["v5", "v6", "policy"],
    )
    torch.set_num_threads(1)
    run(parser.parse_args())
