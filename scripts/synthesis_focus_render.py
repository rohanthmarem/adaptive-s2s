from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import soxr

from synthesis_focus_study import (
    ARMS, BASELINE, BUNDLE, GRAPH, KERNELS, OUT, PROTOCOL, RATE, ROOT, VOICES,
    clip_id, digest, draws, frozen, sha, target, write_json,
)
from adaptive_s2s.acoustic import HOP_MS, frame_levels_db, speech_mask
from inkling_duplex.synthesis_focus import apply_focus
from inkling_duplex.synthesis_focus_kokoro import FocusVoice

ENCODER = ROOT / "out/encoder_v6/alpha157"
PROJECTION = ROOT / "out/encoder_v6/expresso/focus.npz"
MAIN = ("neutral", "accent_a", "accent_b")


def read(path):
    return json.loads(path.read_text())


def locked(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Run metadata changed at {path}")
    else:
        write_json(path, payload)


def record_wave(audio):
    if audio.dtype != np.float32 or audio.ndim != 1 or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("Expected nonempty, finite float32 waveform")
    return dict(pcm_sha256=sha(audio.tobytes()), samples=len(audio))


def onset(audio):
    active = np.flatnonzero(speech_mask(frame_levels_db(audio, RATE)))
    if not len(active):
        raise ValueError("Missing speech")
    return int(active[0] * HOP_MS)


def measure(fn, *args, **kwargs):
    cpu, wall = process_time(), perf_counter()
    result = fn(*args, **kwargs)
    elapsed = (perf_counter() - wall) * 1000
    return result, dict(wall_ms=elapsed, cpu_ms=(process_time() - cpu) * 1000)


def renderer(kind, threads):
    from inkling_duplex.speech import KokoroOnnxVoice, WARM_PHRASES
    from synthesis_windows import load_stages

    if kind == "original":
        voice = KokoroOnnxVoice(cpu_bundle=BASELINE, cpu_threads=threads)
        voice.warm()
        sessions = [voice.tts._load().sess]
        model = voice
    else:
        voice, stages = load_stages(threads, directory=BUNDLE)
        sessions = [stages.utterance, stages.vocoder]
        model = FocusVoice(voice, stages, voice.tts._load().tokenizer.vocab)
        model.warm()
    for session in sessions:
        if session.get_providers() != ["CPUExecutionProvider"] or session.get_session_options().intra_op_num_threads != threads:
            raise ValueError("Expected capped CPU-only synthesis")
    for phrase in WARM_PHRASES:
        model.synthesize(phrase)
    return voice, model


def render_draw(folder, index, row, kind, voice, model):
    style = SimpleNamespace(speed=row["speed"])
    voice.voice = row["voice"]
    metadata = dict(pair=row["pair"], text=row["text"], speed=row["speed"], voice=row["voice"])
    if kind == "original":
        wave, latency = measure(model.synthesize, row["text"], style)
        return metadata | dict(latency=latency, onset_ms=onset(wave), **record_wave(wave))
    captured, latency = measure(model.render, row["text"], style)
    base = record_wave(captured.audio)
    clips = {}
    offset = index % len(ARMS)
    for arm in ARMS[offset:] + ARMS[:offset]:
        request = target(row, arm)
        mode = arm.split("_")[0] if request else "accent"
        result, cost = measure(apply_focus, captured.audio, captured.words, request, mode=mode)
        identifier = clip_id(row, arm)
        sf.write(folder / "clips" / (identifier + ".wav"), result.audio, RATE, subtype="FLOAT")
        clips[arm] = dict(
            id=identifier, words=[asdict(w) for w in result.words], status=result.status, latency=cost,
            added=result.added, gain_db=result.gain_db, cycles=result.cycles, **record_wave(result.audio),
        )
    if base != record_wave(captured.audio):
        raise ValueError("Synthesis was mutated")
    return metadata | dict(latency=latency, clips=clips, **base)


def render(folder, threads):
    from adaptive_s2s.tts import CACHE, calibration_path

    cfg = read(PROTOCOL)
    files = cfg["model"]["full_utterance_stages"]
    if (
        digest(BASELINE / "kokoro.onnx") != GRAPH or digest(BASELINE / "synthesis.dylib") != KERNELS
        or digest(CACHE / "voices-v1.0.bin") != VOICES or any(digest(BUNDLE / k) != v for k, v in files.items())
        or any(calibration_path(voice).exists() for voice in cfg["design"]["speakers"])
    ):
        raise ValueError("Changed Kokoro graph, voice, calibration or CPU kernel")
    for sub in ("clips", "original", "timed"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    cases = draws()
    for left in range(0, len(cases), 6):
        kinds = ("original", "timed") if (left // 6) % 2 == 0 else ("timed", "original")
        for kind in kinds:
            todo = []
            for index, row in enumerate(cases[left:left + 6], left):
                file = folder / kind / (row["pair"] + ".json")
                if not file.exists():
                    todo.append((index, row, file))
            if not todo:
                continue
            voice, model = renderer(kind, threads)
            for index, row, file in todo:
                item = render_draw(folder, index, row, kind, voice, model)
                write_json(file, item)
                print(kind, index + 1, round(item["latency"]["wall_ms"]), flush=True)
            del model, voice
            gc.collect()
    signals = [
        dict(id=item["id"], pcm_sha256=item["pcm_sha256"], file=f"clips/{item['id']}.wav")
        for item in all_clips(folder, ARMS)
    ]
    locked(folder / "signals.json", sorted(signals, key=lambda r: r["id"]))


def all_clips(folder, arms):
    for row in draws():
        data = read(folder / "timed" / (row["pair"] + ".json"))
        for arm in arms:
            item = data["clips"][arm]
            if item["id"] != clip_id(row, arm):
                raise ValueError("Clip identity changed")
            yield item


def waveform(folder, item):
    audio, rate = sf.read(folder / "clips" / (item["id"] + ".wav"), dtype="float32")
    if rate != RATE or record_wave(audio) != {k: item[k] for k in ("pcm_sha256", "samples")}:
        raise ValueError("Saved waveform changed")
    return audio


def v6():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from adaptive_s2s.types import Transcript, Word
    from v6_tokens import AcousticUnits, AffectRuntime, WordFocus, encode_note

    runtime = AffectRuntime.load(ENCODER)
    units = runtime.units or AcousticUnits.load(ENCODER)
    head = WordFocus.load(PROJECTION, ENCODER)

    def predict(sound, timed):
        transcript = Transcript(timed["text"], [Word(**w) for w in timed["words"]])
        trace = encode_note(sound, runtime, units, transcript, 1, "turn", focus=head)
        return dict(words=[
            dict(text=w["text"], start=float(w["start"]), end=float(w["end"]), focus_id=w.get("focus_id"))
            for w in trace["words"]
        ])

    return predict


def evaluate(folder, stage, controls):
    if stage == "detector":
        locked(folder / "detector.json", {
            "encoder": digest(ENCODER / "ticks.onnx"), "projection": digest(PROJECTION),
            "programs": {p: digest(ROOT / p) for p in (
                "scripts/v6_tokens.py", "src/adaptive_s2s/word_focus.py", "src/adaptive_s2s/affect_onnx.py",
            )},
            "clock": "whisper_base_en", "chunk": 1, "context": "turn",
        })
    predictor = None
    for i, item in enumerate(all_clips(folder, ARMS if controls else MAIN)):
        key = item["pcm_sha256"]
        path = folder / stage / (key + ".json")
        if path.exists():
            continue
        wave = soxr.resample(waveform(folder, item), RATE, 16000)
        if stage == "asr":
            if predictor is None:
                from benchmark_spoken_reasoning import recognition

                predictor = recognition().transcribe
            transcript = predictor(wave)
            result = dict(text=transcript.text, words=[
                dict(text=w.text, start=float(w.start), end=float(w.end), prob=float(w.prob)) for w in transcript.words
            ])
        else:
            decoded = read(folder / "asr" / (key + ".json"))
            if decoded["pcm_sha256"] != key:
                raise ValueError("Mismatched detector clock")
            if predictor is None:
                predictor = v6()
            result = predictor(wave, decoded)
        write_json(path, result | dict(pcm_sha256=key))
        if i % 10 == 0:
            print(stage, i + 1, flush=True)


def guarded(stage):
    import guard_spoken_reasoning as guard

    guard.OUT = OUT
    guard.CAP_MIB = 980
    guard.STOP_AFTER_S = -1
    OUT.mkdir(parents=True, exist_ok=True)
    os.setpriority(os.PRIO_PROCESS, 0, max(18, os.getpriority(os.PRIO_PROCESS, 0)))
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard.preflight()
        env = guard.environment() | {"SYNTHESIS_FOCUS_PARENT": str(os.getpid())}
        child = subprocess.Popen([sys.executable, "-u", *sys.argv], cwd=ROOT, env=env, stdin=subprocess.DEVNULL)
        guard.supervise(child, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("render", "asr", "detector"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, choices=(1, 4), default=1)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in {"", ".."}:
        parser.error("Expected a local experiment name")
    if os.environ.get("SYNTHESIS_FOCUS_PARENT") != str(os.getppid()):
        guarded(f"{args.name}-{args.stage}")
    else:
        folder = OUT / args.name
        locked(folder / "config.json", dict(protocol=frozen(), threads=args.threads, runner=digest(Path(__file__))))
        if args.stage == "render":
            render(folder, args.threads)
        else:
            evaluate(folder, args.stage, args.controls)
