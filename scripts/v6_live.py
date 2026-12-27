import argparse
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from phase5_dataset import verify_ranking_clips

from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer
from inkling_duplex.engine import Settings
from inkling_duplex.live import FileSource, LiveComponents, converse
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
    endpoints = [event for event in summary["events"] if event["type"] == "endpoint" and event.get("heard")]
    ticks = [r["seconds"] for r in summary["timings"] if r["kind"] == "affect"]
    first = audio_latency(log.with_suffix(".wav"), endpoints[0]["t"]) if endpoints else None
    spoken = [a["text"] for a in assistant if a["text"].strip()]
    ok = first is not None and first >= 0 and len(user) > 0 and bool(spoken)
    if any("<|" in text or re.search(r"\b(?:hesitation|urgency|tone|evidence)=", text) for text in spoken):
        ok = False
    checks = [e["check"]["action"] for e in endpoints if "check" in e]
    tokens = [t for e in endpoints for t in e.get("acoustic_units", {}).get("tokens", [])]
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
        "word_scores": sum("focus_id" in w for e in endpoints for w in e.get("acoustic_units", {}).get("words", [])),
        "word_timing": [e.get("acoustic_units", {}).get("focus", {}).get("timing") for e in endpoints],
        "word_cues": sum(" emphasis=w" in t.get("cue_suffix", "") for t in user),
        "word_affects": sum("affect" in w for e in endpoints for w in e.get("acoustic_units", {}).get("words", [])),
        "scored_pairs": sum("event_scores" in t for t in tokens),
        "word_aligned_pairs": sum(t["word_index"] is not None for t in tokens),
        "stage_ms": stage_ms,
        "styles": sum(c["style"] is not None for c in voice.calls),
        "affect_calls": len(ticks),
        "affect_ms_total": sum(ticks) * 1000,
        "audio_after_endpoint_s": first,
        "queued_after_endpoint_s": summary["endpoint_to_audio_s"],
        "first_token_s": [s["first_token_s"] for s in llm.streams if "first_token_s" in s],
        "finished_streams": sum(s["complete"] for s in llm.streams),
        "cue_suffixes": [t["cue_suffix"] for t in user],
        "status": "heard" if ok else "missing_or_invalid",
    }


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    if len(set(args.arms)) != len(args.arms):
        raise ValueError("Duplicate arms would overwrite the matched audio")
    if "aligned-focus" in args.arms and not args.word_timing:
        raise ValueError("The aligned focus arm needs a timing projection")
    if {"focus", "aligned-focus"}.intersection(args.arms) and not args.word_focus:
        raise ValueError("The focus arm needs the calibrated word gate")
    if "check-hidden" in args.arms and not args.check_head:
        raise ValueError("A bound planner is required for the hidden check")
    clips = verify_ranking_clips()[: args.limit]
    turn = PinnedTurnEnd() if args.endpoint == "smart" else StaticTurnEnd()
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
    profiles = {
        "v5": (None, "raw", False),
        "v6": (args.encoder, "raw", False),
        "local": (args.encoder, "raw", False),
        "segmented": (args.encoder, "raw", False),
        "recent": (args.encoder, "raw", False),
        "focus": (args.encoder, "raw", False),
        "aligned-focus": (args.encoder, "raw", False),
        "guarded": (args.encoder, "guarded", False),
        "policy": (args.encoder, "policy", False),
        "planner": (args.encoder, "planner", False),
        "planner-text": (args.encoder, "planner-text", False),
        "preview": (args.encoder, "policy", True),
        "reasoning": (args.encoder, "policy", False),
        "grounding": (args.encoder, "policy", False),
        "check-hidden": (args.encoder, "check-hidden", False),
        "check-text": (args.encoder, "check-text", False),
        "check-contour": (args.encoder, "check-contour", False),
    }
    for i, clip in enumerate(clips):
        for arm in args.arms if i % 2 == 0 else reversed(args.arms):
            path, reply_policy, preview = profiles[arm]
            settings = Settings(
                use_prosody=True,
                affect_encoder=str(path) if path else None,
                reply_policy=reply_policy,
                preview_speech=preview,
                use_reasoning=arm == "reasoning",
                use_grounding=arm == "grounding",
                local_affect=arm == "local",
                segmented_affect=arm == "segmented",
                recent_affect=arm == "recent",
                word_focus=str(args.word_focus) if arm in ("focus", "aligned-focus") else None,
                word_timing=str(args.word_timing) if arm == "aligned-focus" else None,
                planner_checkpoint=str(args.check_head) if arm == "check-hidden" else None,
                end_silence_s=0.2 if args.endpoint == "smart" else 0.55,
            )
            timed, styled = TimedInkling(llm), StyledVoice(voice)
            components = LiveComponents(
                recognizer,
                SileroStream() if args.endpoint == "smart" else EnergyVoiceActivity(),
                turn,
                styled,
                timed,
                prosody=CausalProsodyAnalyzer.from_checkpoint(affect_path=path),
            )
            log = args.out / f"{arm}_{i}.json"
            summary = converse(
                FileSource(Path(clip["path"]), tail_s=args.tail),
                settings,
                args.url,
                log,
                components,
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
            log.with_suffix(".trace.json").write_text(
                json.dumps(
                    metadata | {"streams": timed.streams, "synthesis_calls": styled.calls},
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
            (args.out / "replay.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
            print(
                arm,
                result["id"],
                result["valid"],
                result["affect_calls"],
                result["audio_after_endpoint_s"],
                flush=True,
            )
    llm.client.close()
    if not all(r["valid"] and r["styles"] and (r["arm"] == "v5" or r["affect_calls"]) for r in results):
        raise RuntimeError("Some live turns lacked styled speech, streamed encoding or valid PCM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8091")
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--max-tokens", type=int, default=56)
    parser.add_argument("--limit", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--tail", type=float, default=17.0)
    parser.add_argument("--check-head", type=Path)
    parser.add_argument("--word-focus", type=Path)
    parser.add_argument("--word-timing", type=Path)
    parser.add_argument("--endpoint", choices=["smart", "energy"], default="energy")
    parser.add_argument("--append-prefill", action="store_true")
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=[
            "v5",
            "v6",
            "local",
            "segmented",
            "recent",
            "focus",
            "aligned-focus",
            "guarded",
            "policy",
            "preview",
            "reasoning",
            "grounding",
            "planner",
            "planner-text",
            "check-hidden",
            "check-contour",
            "check-text",
        ],
        default=["v5", "v6", "policy"],
    )
    torch.set_num_threads(1)
    run(parser.parse_args())
