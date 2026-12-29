from __future__ import annotations

import argparse
import io
import time
import wave
from importlib.metadata import version
from pathlib import Path

from .archive import PREPARED, audio_path, wav_info
from .common import (
    PLAN, SOURCE, WORK, check_id, checkpoint, load, offline, ordered, pin, require, seal, show, subset, verify_files,
)


def snapshot(model):
    repo = "models--" + model["repository"].replace("/", "--")
    return Path.home() / ".cache/huggingface/hub" / repo / "snapshots" / model["revision"]


def keys_for(tasks, pilot):
    require(len(tasks) == SOURCE["target_rows"], "wrong_cohort")
    return subset(tasks, "pilot") if pilot else ordered(tasks, "full")


def speech_refs(tasks, keys):
    references = {}
    for key in keys:
        for clip in tasks[key]["audio"]:
            digest = check_id(clip["sha256"])
            require(references.setdefault(digest, clip) == clip, "inconsistent_audio")
    return references


def speech16(clip):
    import numpy as np
    import soxr

    raw = audio_path(clip["sha256"]).read_bytes()
    require(wav_info(raw) == clip, "changed_wav")
    with wave.open(io.BytesIO(raw), "rb") as stream:
        samples = np.frombuffer(stream.readframes(clip["frames"]), dtype="<i2")
    require(len(samples) == clip["frames"], "incomplete_waveform")
    return soxr.resample(samples.astype(np.float32) / 32768, 48000, 16000, quality="HQ")


def recognizer(config):
    from faster_whisper import WhisperModel

    folder = snapshot(config)
    verify_files(folder, config["files"])
    require({p.name for p in folder.iterdir() if p.is_file()} == set(config["files"]), "asr_snapshot")
    return WhisperModel(str(folder), device=config["device"], compute_type=config["compute_type"],
                        cpu_threads=config["threads"], num_workers=1, local_files_only=True)


def transcribe(model, signal, config):
    segments, _ = model.transcribe(signal, **config["options"])
    return " ".join(s.text.strip() for s in segments).strip()


def cache_entry(path, *, clip, engine, recognize):
    if not path.exists():
        start = time.perf_counter_ns()
        value = recognize()
        duration = time.perf_counter_ns() - start
        require(isinstance(value, str), "missing_final_asr")
        seal(path, "recognized", {"clip": clip, "engine": engine, "text": value, "elapsed_ns": duration})
    entry = load(path, "recognized")
    require(entry["clip"] == clip and entry["engine"] == engine
            and type(entry["text"]) is str and entry["elapsed_ns"] >= 0, "asr_cache_identity")
    return entry


def recognition_path(pilot):
    return WORK / ("asr_pilot.json" if pilot else "asr.json")


def read_asr(tasks, prepared_pin, asr_pin, pilot):
    source = load(recognition_path(pilot), "asr", check_id(asr_pin))
    require(source["prepared"] == prepared_pin and source["pilot"] is pilot, "asr_scope")
    expected = speech_refs(tasks, keys_for(tasks, pilot))
    require(set(source["entries"]) == set(expected), "incomplete_asr")
    for digest, clip in expected.items():
        entry = source["entries"][digest]
        require(entry["clip"] == clip and entry["engine"] == pin(source["engine"]), "asr_reassignment")
    return source


def run(prepared_pin, pilot, pilot_pin):
    config = PLAN["asr"]
    tasks = load(PREPARED, "prepared", check_id(prepared_pin))["tasks"]
    clips = speech_refs(tasks, keys_for(tasks, pilot))
    engine = {"settings": config, "software": {p: version(p) for p in ("faster-whisper", "ctranslate2", "soxr")},
              "source": checkpoint(Path(__file__))}
    digest = pin(engine)
    if not pilot:
        previous = read_asr(tasks, prepared_pin, pilot_pin, True)
        require(previous["engine"] == engine, "asr_engine_changed")
    entries, model = {}, None
    start = time.perf_counter_ns()
    for key, clip in clips.items():
        path = WORK / "asr" / digest / (key + ".json")
        if not path.exists() and model is None:
            model = recognizer(config)
        entries[key] = cache_entry(path, clip=clip, engine=digest,
                                   recognize=lambda: transcribe(model, speech16(clip), config))
    if not pilot:
        require(all(entries[k] == v for k, v in previous["entries"].items()), "pilot_asr_changed")
    result = {"prepared": prepared_pin, "pilot": pilot, "engine": engine, "entries": entries}
    key = seal(recognition_path(pilot), "asr", result)
    return {"pin": key, "unique_clips": len(clips), "frames": sum(r["frames"] for r in clips.values()),
            "asr_ns": sum(x["elapsed_ns"] for x in entries.values()), "stage_ns": time.perf_counter_ns() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-pin", required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--pilot", action="store_true")
    stage.add_argument("--pilot-pin")
    args = parser.parse_args()
    offline()
    show(run(args.prepared_pin, args.pilot, args.pilot_pin))


if __name__ == "__main__":
    main()
