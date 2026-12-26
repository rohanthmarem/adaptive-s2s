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
from inkling_duplex.speech import EnergyVoiceActivity, KokoroOnnxVoice, StaticTurnEnd, WhisperWordRecognizer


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
        self.calls.append({"text": text, "style": asdict(style) if style else None,
                           "samples": len(samples), "seconds": time.perf_counter() - start})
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
    return dict(
        valid=ok, users=len(user), prompts=len(llm.streams), replies=len(spoken),
        styles=sum(c["style"] is not None for c in voice.calls),
        affect_calls=len(ticks), affect_ms_total=sum(ticks) * 1000,
        audio_after_endpoint_s=first, queued_after_endpoint_s=summary["endpoint_to_audio_s"],
        first_token_s=[s["first_token_s"] for s in llm.streams if "first_token_s" in s],
        finished_streams=sum(s["complete"] for s in llm.streams),
        cue_suffixes=[t["cue_suffix"] for t in user],
        status="heard" if ok else "missing_or_invalid",
    )


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    clips = verify_ranking_clips()[:args.limit]
    voice = KokoroOnnxVoice(voice="af_heart", speed=1.0)
    recognizer = WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    llm = Inkling(args.url, slot=0, max_tokens=args.max_tokens, temperature=0.0, lora=[{"id": 0, "scale": 1.0}])
    recognizer.words(np.zeros(16000, np.float32))
    voice.warm()
    results = []
    profiles = {
        "v5": (None, "raw", False),
        "v6": (args.encoder, "raw", False),
        "guarded": (args.encoder, "guarded", False),
        "policy": (args.encoder, "policy", False),
        "planner": (args.encoder, "planner", False),
        "planner-text": (args.encoder, "planner-text", False),
        "preview": (args.encoder, "policy", True),
    }
    for i, clip in enumerate(clips):
        for arm in args.arms if i % 2 == 0 else reversed(args.arms):
            path, reply_policy, preview = profiles[arm]
            settings = Settings(use_prosody=True, affect_encoder=str(path) if path else None,
                                reply_policy=reply_policy, preview_speech=preview, end_silence_s=0.55)
            timed, styled = TimedInkling(llm), StyledVoice(voice)
            components = LiveComponents(
                recognizer, EnergyVoiceActivity(), StaticTurnEnd(), styled, timed,
                prosody=CausalProsodyAnalyzer.from_checkpoint(affect_path=path),
            )
            log = args.out / f"{arm}_{i}.json"
            summary = converse(FileSource(Path(clip["path"]), tail_s=args.tail), settings, args.url, log, components)
            result = measure(summary, log, timed, styled)
            metadata = {"model_id": args.model_id, "encoding": str(path) if path else None,
                        "synthesis": os.environ.get("INKLING_KOKORO_CPU", "default"), "settings": asdict(settings)}
            log.with_suffix(".trace.json").write_text(json.dumps(
                metadata | {"streams": timed.streams, "synthesis_calls": styled.calls}, indent=2, allow_nan=False) + "\n")
            result.update(arm=arm, source=clip["corpus"], rank=clip["rank_probe"], id=clip["sentence_code"])
            results.append(result)
            (args.out / "replay.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
            print(arm, result["id"], result["valid"], result["affect_calls"], result["audio_after_endpoint_s"], flush=True)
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
    parser.add_argument("--arms", nargs="+", choices=["v5", "v6", "guarded", "policy", "preview", "planner", "planner-text"],
                        default=["v5", "v6", "policy"])
    torch.set_num_threads(1)
    run(parser.parse_args())
