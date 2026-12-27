from __future__ import annotations

import math
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from reasoning_direct_data import audio_path, clips
from reasoning_direct_store import (
    ROOT, committed, digest, file_hash, frozen, implementation, protocol, rank, read, require, save, sha,
)


def recognition_model():
    from faster_whisper import WhisperModel
    from inkling_duplex.speech import WhisperWordRecognizer

    frozen("src/adaptive_s2s/asr.py", "src/inkling_duplex/speech.py")
    spec = protocol()["inference"]["asr"]
    prior = read(ROOT / "experiments/decode/whisper/protocol.json")["whisper"]
    folder = Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots"
    path = folder / spec["revision"]
    expected = {
        "model.bin": spec["model_bin_sha256"], "vocabulary.txt": prior["vocabulary_txt"],
        "tokenizer.json": prior["tokenizer_json"], "config.json": prior["config_json"],
    }
    require(all(file_hash(path / name) == check for name, check in expected.items()), "ASR cache drift")
    versions = {key: version(key) for key in prior["packages"]}
    require(versions == prior["packages"], "Different ASR package versions")
    recognizer = WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    recognizer.asr._model = WhisperModel(
        str(path), device="cpu", compute_type="int8", cpu_threads=1, num_workers=1, local_files_only=True,
    )
    return recognizer, {
        "config": spec, "files": expected, "versions": versions | {"soundfile": version("soundfile")},
        "cpu_threads": 1, "workers": 1, "code": implementation("asr"),
    }


def load_audio(study, clip):
    import numpy as np
    import soundfile as sf
    import soxr

    source = audio_path(study, clip["id"])
    require(file_hash(source) == clip["file_sha256"], "WAV changed since selection")
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    require(audio.shape == (clip["frames"], clip["channels"]) and rate == clip["hz"], "Audio shape drift")
    mono = audio.mean(axis=1)
    if rate != 16000:
        mono = soxr.resample(mono, rate, 16000, quality="HQ")
    require(len(mono) > 0 and np.isfinite(mono).all() and mono.any(), "Invalid normalized audio")
    return np.ascontiguousarray(mono, dtype="<f4")


def transcribe(recognizer, pcm):
    from inkling_duplex.speech import recognize_speech

    start = time.perf_counter()
    answer = recognize_speech(recognizer, pcm, numeric_spacing=False)
    seconds = time.perf_counter() - start
    return {"text": answer.text, "asr_s": seconds, "words": len(answer.words)}


def cached(path, identity, compute):
    if not path.exists():
        row = {"identity": identity, "result": compute()}
        save(path, row | {"sha256": digest(row)})
    row = read(path)
    check = row.pop("sha256")
    require(row["identity"] == identity and digest(row) == check, "Stale or partial recognition")
    result = row["result"]
    require(
        set(result) == {"text", "asr_s", "words"} and isinstance(result["text"], str)
        and type(result["words"]) is int and result["words"] >= 0
        and math.isfinite(result["asr_s"]) and result["asr_s"] >= 0,
        "Invalid recognition fields",
    )
    return result


def run(study, phase):
    committed(study.public("audio"))
    selected = clips(study, phase)
    require(selected, "No eligible audio")
    model, config = recognition_model()
    setup = digest(config)
    parent = file_hash(study.public("audio"))
    rows = []
    for clip in selected:
        key = clip["id"]
        pcm = load_audio(study, clip)
        views = ("raw", "prefix") if phase == "dev" else ("raw",)
        for view in views:
            sample = pcm if view == "raw" else pcm[:len(pcm) // 2]
            identity = {
                "clip": key, "view": view, "config": setup, "audio": parent,
                "samples": len(sample), "pcm_sha256": sha(sample.tobytes()),
            }
            target = study.root / phase / "asr" / f"{key}_{view}.json"
            result = cached(target, identity, lambda: transcribe(model, sample))
            rows.append(identity | result)
    expected = {f"{r['clip']}_{r['view']}.json" for r in rows}
    actual = {p.name for p in (study.root / phase / "asr").glob("*.json")}
    require(expected == actual, "Unexpected recognitions in stage")
    full = {r["pcm_sha256"] for r in rows if r["view"] == "raw"}
    require(len(full) == len(selected), "Normalized recording collision")
    if phase == "blind":
        previous = {r["pcm_sha256"] for r in study.load("dev_asr", ("audio",)) if r["view"] == "raw"}
        require(not previous.intersection(full), "Cross-phase normalized recording collision")
    else:
        packet = {rank("prefix", r["clip"])[:12]: r["text"] for r in rows if r["view"] == "prefix"}
        require(len(packet) == len(selected), "Duplicate partial-audio key")
        save(study.local("prefix_review"), packet)
    summary = {
        "inputs": Counter(r["view"] for r in rows), "running_s": sum(r["asr_s"] for r in rows),
        "audio_s": sum(r["samples"] for r in rows) / 16000, "unique_full_pcm": len(full), "runtime": config,
    }
    study.seal(phase + "_asr", rows, summary, ("audio",))
    print({k: v for k, v in summary.items() if k != "runtime"})


def prefix_lock(study):
    rows = study.load("dev_asr", ("audio",))
    packet = {rank("prefix", r["clip"])[:12]: r["text"] for r in rows if r["view"] == "prefix"}
    require(packet == read(study.local("prefix_review")), "Partial transcript drift")
    grades = read(study.local("prefix_labels"))
    require(set(grades) == {"packet_sha256", "labels"} and grades["packet_sha256"] == digest(packet)
            and set(grades["labels"]) == set(packet)
            and set(grades["labels"].values()) <= {"sufficient", "insufficient", "ambiguous"},
            "Prefix judgments incomplete")
    study.seal(
        "dev_prefix", grades, {"counts": Counter(grades["labels"].values()), "packet_sha256": digest(packet)},
        ("dev_asr",),
    )
