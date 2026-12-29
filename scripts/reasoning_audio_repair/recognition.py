from __future__ import annotations

import argparse
import time
from importlib.metadata import version
from pathlib import Path

from .archive import PREPARED, audio_path
from .audio_only import read_audio
from .common import (
    PLAN, SOURCE, WORK, check_id, checkpoint, load, offline, ordered, pin, require, seal, show, subset, verify_files,
)
from .pcm import resample16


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
    return resample16(audio_path(clip["sha256"]).read_bytes(), clip)


def recognizer(config):
    from faster_whisper import WhisperModel

    folder = snapshot(config)
    verify_files(folder, config["files"])
    require({p.name for p in folder.iterdir() if p.is_file()} == set(config["files"]), "asr_snapshot")
    model = WhisperModel(str(folder), device=config["device"], compute_type=config["compute_type"],
                         cpu_threads=config["threads"], num_workers=1, local_files_only=True)
    runtime = model.model
    require(runtime.device == "cpu" and runtime.compute_type in ("int8", "int8_float32")
            and runtime.num_workers == 1, "unexpected_asr_backend")
    return model


def transcribe(model, signal, config):
    segments, _ = model.transcribe(signal, **config["options"])
    return " ".join(s.text.strip() for s in segments).strip()


def validate_entry(entry, clip, engine):
    require(entry["clip"] == clip and entry["engine"] == engine and type(entry["text"]) is str,
            "asr_cache_identity")
    require(all(type(entry[k]) is int and entry[k] >= 0 for k in ("input_ns", "recognition_ns", "elapsed_ns"))
            and entry["elapsed_ns"] == entry["input_ns"] + entry["recognition_ns"], "asr_time")


def cache_entry(path, *, clip, engine, recognize, read_signal=None):
    if not path.exists():
        start = time.perf_counter_ns()
        if read_signal is None:
            ready = start
            value = recognize()
        else:
            signal = read_signal()
            ready = time.perf_counter_ns()
            value = recognize(signal)
        end = time.perf_counter_ns()
        require(isinstance(value, str), "missing_final_asr")
        seal(path, "recognized", {"clip": clip, "engine": engine, "text": value, "elapsed_ns": end - start,
                                  "input_ns": ready - start, "recognition_ns": end - ready})
    entry = load(path, "recognized")
    validate_entry(entry, clip, engine)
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
        validate_entry(entry, clip, pin(source["engine"]))
    return source


def run(prepared_pin, pilot, pilot_pin, *, fresh=False):
    config = PLAN["asr"]
    tasks = read_audio(PREPARED, check_id(prepared_pin))
    clips = speech_refs(tasks, keys_for(tasks, pilot))
    engine = {"settings": config, "prepared": prepared_pin,
              "software": {p: version(p) for p in ("faster-whisper", "ctranslate2", "soxr", "numpy", "tokenizers")},
              "projection": checkpoint(Path(__file__).with_name("audio_only.py")),
              "source": checkpoint(Path(__file__)), "pcm": checkpoint(Path(__file__).with_name("pcm.py")),
              "riff": checkpoint(Path(__file__).with_name("riff.py"))}
    digest = pin(engine)
    if not pilot:
        previous = read_asr(tasks, prepared_pin, pilot_pin, True)
        require(previous["engine"] == engine, "asr_engine_changed")
    paths = {key: WORK / "asr" / digest / (key + ".json") for key in clips}
    cached = {key for key, path in paths.items() if path.exists()}
    if fresh:
        require(cached == (set() if pilot else set(previous["entries"]))
                and not recognition_path(pilot).exists(), "unexpected_cache")
    if not pilot:
        for key, expected in previous["entries"].items():
            require(key in cached and load(paths[key], "recognized") == expected, "changed_pilot")
    entries, model = {}, None
    load_ns = 0
    start = time.perf_counter_ns()
    for key, clip in clips.items():
        path = paths[key]
        if key not in cached and model is None:
            before = time.perf_counter_ns()
            model = recognizer(config)
            load_ns = time.perf_counter_ns() - before
        require(path.exists() == (key in cached), "cache_changed")
        entries[key] = cache_entry(path, clip=clip, engine=digest, read_signal=lambda: speech16(clip),
                                   recognize=lambda signal: transcribe(model, signal, config))
    if not pilot:
        require(all(entries[k] == v for k, v in previous["entries"].items()), "pilot_asr_changed")
    result = {"prepared": prepared_pin, "pilot": pilot, "engine": engine, "entries": entries}
    key = seal(recognition_path(pilot), "asr", result)
    return {"pin": key, "unique_clips": len(clips), "frames": sum(r["frames"] for r in clips.values()),
            "cached_clips": len(cached), "model_load_ns": load_ns,
            "computed_ns": sum(row["elapsed_ns"] for k, row in entries.items() if k not in cached),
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
