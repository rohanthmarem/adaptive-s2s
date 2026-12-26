from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark_policy_check_whisper import MODEL, REVISION, WEIGHTS
from eval_policy import write_json
from policy_check_data import digest
from policy_check_hidden import cpu
from policy_check_live_data import (
    BASE,
    BUNDLE,
    HEAD,
    OUT,
    PROTOCOL,
    identifier,
    inventory,
    paired,
    wave,
)
from threadpoolctl import threadpool_limits

from adaptive_s2s.asr import WhisperASR
from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer, extract_causal_frames
from adaptive_s2s.types import Transcript, Word
from inkling_duplex.engine import Settings
from inkling_duplex.live import FileSource, LiveComponents, converse
from inkling_duplex.speech import (
    EnergyVoiceActivity,
    StaticTurnEnd,
    WhisperWordRecognizer,
)


class CachedWhisper(WhisperASR):
    def __init__(self, out):
        import ctranslate2
        import faster_whisper
        from huggingface_hub import hf_hub_download

        super().__init__(model_name="base.en", device="cpu", compute_type="int8")
        path = Path(hf_hub_download(MODEL, "model.bin", revision=REVISION, local_files_only=True))
        if digest(path) != WEIGHTS:
            raise ValueError("Wrong Whisper checkpoint")
        self.root = path.parent
        self.out = out
        self.config = {
            "weights": WEIGHTS,
            "revision": REVISION,
            "ctranslate2": ctranslate2.__version__,
            "faster_whisper": faster_whisper.__version__,
            "compute_type": self.compute_type,
            "recognizer": digest(Path("src/adaptive_s2s/asr.py")),
        }
        self.calls = 0
        self.read_only = False

    def transcribe(self, audio16k):
        source = hashlib.sha256(audio16k).hexdigest()
        target = self.out / f"{source}.json"
        if target.exists():
            data = json.loads(target.read_text())
            if data["config"] != self.config or data["pcm_sha256"] != source:
                raise ValueError("ASR cache mismatch")
            return Transcript(data["text"], [Word(**w) for w in data["words"]], model=self.model_name)
        if self.read_only:
            raise ValueError("Unrecognized audio in a cache-only replay")
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                str(self.root),
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=1,
                num_workers=1,
                local_files_only=True,
            )
        result = super().transcribe(audio16k)
        self.calls += 1
        write_json(
            target,
            {
                "config": self.config,
                "pcm_sha256": source,
                "text": result.text,
                "words": [asdict(w) for w in result.words],
            },
        )
        return result


class ObservedProsody(CausalProsodyAnalyzer):
    def analyze(self, audio, text, words, *, affect_stream=None):
        if affect_stream is None or affect_stream.samples != len(audio) // 1280 * 1280:
            raise ValueError("Missing turn endpoint")
        before = self.meter["ticks"]
        output = super().analyze(audio, text, words, affect_stream=affect_stream)
        if before != self.meter["ticks"]:
            raise ValueError("Prosody repeated v6 inference")
        self.observations.append((audio, text, words, affect_stream))
        return output


class Silent:
    def stream(self, prompt, stats=None):
        return iter(())

    def synthesize(self, phrase, style=None):
        return np.zeros(0, np.float32)


def equipment(out, locked):
    analyzer = ObservedProsody.from_checkpoint(affect_path=BUNDLE)
    if analyzer.student.checkpoint_sha != locked["student_sha256"]:
        raise ValueError("Changed evidence student")
    analyzer.observations = []
    analyzer.meter = {"ticks": 0}
    encode = analyzer.affect.model.encode

    def counted(x, state=None):
        analyzer.meter["ticks"] += x.shape[1] // 4
        return encode(x, state)

    analyzer.affect.model.encode = counted
    recognizer = WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    recognizer.asr = CachedWhisper(out / "asr")
    settings = Settings(
        reply_policy="check-hidden",
        planner_checkpoint=str(HEAD),
        check_baseline=str(BASE),
        affect_encoder=str(BUNDLE),
        prefix_s=locked["prefix_s"],
        end_silence_s=locked["end_silence_s"],
    )
    components = LiveComponents(
        recognizer,
        EnergyVoiceActivity(locked["vad_db"]),
        StaticTurnEnd(),
        Silent(),
        Silent(),
        prosody=analyzer,
    )
    return settings, components


def replay(row, locked, base, settings, components, *, make_source=FileSource):
    audio = wave(row)
    target = base / "input.wav"
    sf.write(target, np.pad(audio, (round(16000 * locked["lead_s"]), 0)), 16000, subtype="FLOAT")
    analyzer = components.prosody
    analyzer.observations.clear()
    analyzer.meter["ticks"] = 0
    source = make_source(target, tail_s=locked["tail_s"], realtime=False)
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        result = converse(source, settings, "unused", components=components)
    endpoints = [e for e in result["events"] if e["type"] == "endpoint"]
    accepted = [e for e in endpoints if e.get("heard")]
    record = {
        "key": row["key"],
        "endpoints": len(endpoints),
        "recognized": len(accepted),
        "encoded_ticks": analyzer.meter["ticks"],
        "protocol_sha256": digest(PROTOCOL),
        "utterance_sha256": hashlib.sha256(audio).hexdigest(),
    }
    if len(accepted) != len(analyzer.observations):
        raise ValueError("Endpoint and state counts differ")
    if len(endpoints) == len(accepted) == 1:
        sound, text, words, stream = analyzer.observations[0]
        check = accepted[0]["check"]
        if text != accepted[0]["heard"] or check["encoded_ticks"] != stream.samples // 1280:
            raise ValueError("Live trace and retained turn differ")
        if not np.array_equal(sound[: stream.samples], np.concatenate(stream.audio)):
            raise ValueError("Stale utterance reached the policy")
        cache = base / f"{identifier(row)}.npz"
        tmp = cache.with_suffix(".part.npz")
        np.savez(
            tmp,
            frames=extract_causal_frames(sound)[0],
            hidden=np.concatenate([x[0].numpy() for x in stream.segments]),
        )
        tmp.replace(cache)
        record.update(
            text=text,
            words=[list(w) for w in words],
            check=check,
            samples=len(sound),
            signals_sha256=digest(cache),
        )
    if paired(row["key"]):
        recog = components.recognizer
        exact = " ".join(w for w, _, _ in recog.words(audio)).strip()
        record["reference_text"] = exact or recog.transcribe(audio)
    return record


def run(out, limit):
    rows, locked = inventory()
    settings, components = equipment(out, locked)
    base = out / "turns"
    base.mkdir(exist_ok=True, parents=True)
    config = components.recognizer.asr.config
    manifest = out / "recognizer.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Recognizer changed. Use a new output directory")
    write_json(manifest, config)
    for i, row in enumerate(rows[:limit], 1):
        path = base / f"{identifier(row)}.json"
        if path.is_file():
            record = json.loads(path.read_text())
            if record["key"] != row["key"] or record["protocol_sha256"] != digest(PROTOCOL):
                raise ValueError("Stale file-source replay")
            continue
        write_json(path, replay(row, locked, base, settings, components))
        if i <= 3 or i % 50 == 0 or i == min(limit, len(rows)):
            print(i, "completed", components.recognizer.asr.calls, "fresh ASR calls", flush=True)
    (base / "input.wav").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=2120)
    args = parser.parse_args()
    cpu()
    with threadpool_limits(limits=1):
        run(args.out, args.limit)
