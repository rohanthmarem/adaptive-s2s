from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from benchmark_synthesis import ROOT, Replay, inspect_schedule
from adaptive_s2s.asr import cached_model_path
from adaptive_s2s.types import VoiceControls
from inkling_duplex.engine import Settings
from inkling_duplex.live import FileSource, LiveComponents, converse
from inkling_duplex.speech import (
    OUTPUT_RATE, EnergyVoiceActivity, KokoroOnnxVoice, StaticTurnEnd, WhisperWordRecognizer,
)

PROMPTS = {
    "eval_friday_firm": ("Please move our architecture review to Friday.", "friday"),
    "eval_noon_firm": ("I would like to meet at noon tomorrow.", "noon"),
}


class Capture:
    def __init__(self, voice):
        self.voice = voice
        self.warm = voice.warm
        self.cancel = voice.cancel
        self.clips = []

    def synthesize(self, text, style=None):
        samples = self.voice.synthesize(text, style=style)
        if len(samples):
            self.clips.append((text, samples))
        return samples


def check_recording(path, clips):
    audio, rate = sf.read(path, dtype="int16")
    assert rate == OUTPUT_RATE and audio.ndim == 1
    pcm = audio.tobytes()
    offsets = []
    start = 0
    for _, samples in clips:
        encoded = io.BytesIO()
        sf.write(encoded, samples, rate, format="RAW", subtype="PCM_16", endian="CPU")
        chunk = encoded.getvalue()
        offset = pcm.find(chunk, start)
        assert offset >= start and offset % 2 == 0 and not any(pcm[start:offset])
        offsets.append(offset // 2)
        start = offset + len(chunk)
    assert not any(pcm[start:])
    signal = np.flatnonzero(np.abs(audio.astype(np.float32) / 32768) > 0.001)
    assert len(signal)
    return offsets, float(signal[0]) / rate


def replay_turn(path, row, keyword, recognizer, voice, preview, log):
    decoder = Replay(row, include_first_token=True)
    capture = Capture(voice)
    components = LiveComponents(recognizer, EnergyVoiceActivity(), StaticTurnEnd(), capture, decoder)
    settings = Settings(preview_speech=preview, speculate=False, end_silence_s=0.55)
    result = converse(FileSource(path, tail_s=12), settings, "unused", log, components)
    endpoint, = [e for e in result["events"] if e["type"] == "endpoint" and e.get("heard")]
    assert keyword in endpoint["heard"].lower() and len(result["history"]) == 2
    assert result["history"][-1]["text"] == row["text"] == " ".join(p for p, _ in capture.clips)
    offsets, first_signal = check_recording(log.with_suffix(".wav"), capture.clips)
    latency = first_signal - endpoint["t"]
    assert latency >= row["first_token_s"] + inspect_schedule(row)["first_confirmed_ms"] / 1000
    return dict(
        id=row["id"], utterances=len(offsets), samples=sum(len(chunk) for _, chunk in capture.clips),
        offsets=offsets, heard=endpoint["heard"], first_ms=round(latency * 1e3, 2),
        queued_ms=round(result["endpoint_to_audio_s"][0] * 1e3, 2), asr_calls=result["latency"]["asr_calls"],
        first_token_ms=round(row["first_token_s"] * 1e3, 2), max_replay_lag_ms=round(decoder.max_lag * 1e3, 3),
        file=log.with_suffix(".wav").name, exact_played_pcm16=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Check real-time file playback using local voices, Whisper and recorded decoder timings")
    parser.add_argument("--out", type=Path, default=ROOT / "out/synthesis/playback")
    parser.add_argument("--cpu-bundle", type=Path, default=ROOT / "out/synthesis/accelerate")
    parser.add_argument("--threads", type=int, help="Use the same thread cap for both voices")
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error("positive thread count required")
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
    from faster_whisper import WhisperModel

    asr = WhisperWordRecognizer()
    asr.asr._model = WhisperModel(
        cached_model_path("Systran/faster-whisper-base.en"), device="cpu", compute_type="int8",
        cpu_threads=1, num_workers=1, local_files_only=True,
    )
    voices = {
        "stock": KokoroOnnxVoice(cpu_bundle="", cpu_threads=args.threads),
        "native_preview": KokoroOnnxVoice(cpu_bundle=args.cpu_bundle, cpu_threads=args.threads),
    }
    for voice in voices.values():
        voice.warm()
        assert voice.tts._load().sess.get_providers() == ["CPUExecutionProvider"]
    traces = (ROOT / "experiments/synthesis/replay.jsonl").read_text().splitlines()
    schedules = {row["id"]: row for row in map(json.loads, traces)}
    logs = []
    for i, (name, (prompt, keyword)) in enumerate(PROMPTS.items()):
        user, rate = voices["native_preview"].tts.synthesize(prompt, VoiceControls(voice="am_michael"))
        path = args.out / f"{keyword}-question.wav"
        sf.write(path, user, rate, subtype="FLOAT")
        assert keyword in asr.transcribe(FileSource(path, tail_s=0).audio).lower()
        for arm in (voices if i % 2 == 0 else reversed(voices)):
            log = args.out / f"{keyword}-{arm}.json"
            result = replay_turn(path, schedules[name], keyword, asr, voices[arm], arm == "native_preview", log)
            logs.append(dict(arm=arm, threads=voices[arm].tts.cpu_threads, **result))
            print(logs[-1], flush=True)
            (args.out / "checks.json").write_text(json.dumps(logs, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
