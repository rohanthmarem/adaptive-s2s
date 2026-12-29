from __future__ import annotations

import argparse
import os
import re
import sys
from contextlib import contextmanager
from time import perf_counter_ns

from . import recognition
from .archive import PREPARED
from .audio_only import read_audio
from .common import CONFIG, PLAN, SOURCE, Rejected, check_id, checkpoint, encoded, offline, pin, require, sha, show
from .cost import audio_cost, estimate_remaining
from .pcm import inventory


@contextmanager
def silent_runtime():
    saved = (os.dup(1), os.dup(2))
    try:
        with open(os.devnull, "wb", buffering=0) as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for original, saved_fd in enumerate(saved, 1):
            os.dup2(saved_fd, original)
            os.close(saved_fd)


def partition(tasks, cached, pending):
    require(len(cached) + len(pending) == len(tasks)
            and set(cached).isdisjoint(pending) and set(cached) | set(pending) == set(tasks), "task_overlap")
    files, samples, groups = set(), {}, []
    for keys in (cached, pending):
        signals = set()
        count = frames = 0
        for key in keys:
            check_id(key)
            for clip in tasks[key]["audio"]:
                wav = check_id(clip["sha256"])
                signal = check_id(clip["pcm_sha256"])
                require(wav not in files, "waveform_overlap")
                require(samples.setdefault(signal, clip["frames"]) == clip["frames"], "pcm_frames")
                files.add(wav)
                count += 1
                signals.add(signal)
                frames += clip["frames"]
        groups.append(({"dialogues": len(keys), "clips": count, "frames": frames}, signals))
    (reused, first), (new, rest) = groups
    shared = first & rest
    return {"reused": reused, "new": new, "unique_pcm": len(samples), "shared_pcm": len(shared),
            "shared_pcm_frames": sum(samples[key] for key in shared)}


def local_file(path):
    root = recognition.WORK
    require(path.resolve() == root.resolve() / path.relative_to(root)
            and path.is_file() and path.stat().st_nlink == 1, "cache_redirect")


def exact_bytes(path, kind, value, protocol):
    local_file(path)
    envelope = {"protocol": protocol, "kind": kind, "body": value}
    payload = encoded({**envelope, "sha256": pin(envelope)}) + b"\n"
    require(path.stat().st_size == len(payload) and checkpoint(path) == sha(payload), "broken_seal")


def checked_cache(tasks, key, digest, pilot):
    path = recognition.recognition_path(pilot)
    local_file(path)
    protocol = checkpoint(CONFIG)
    record = recognition.read_asr(tasks, key, digest, pilot)
    exact_bytes(path, "asr", record, protocol)
    folder = recognition.WORK / "asr" / pin(record["engine"])
    require(folder.resolve() == recognition.WORK.resolve() / "asr" / folder.name and folder.is_dir(),
            "cache_redirect")
    entries = record["entries"]
    require({item.name for item in folder.iterdir()} == {k + ".json" for k in entries}, "unexpected_cache")
    for name, value in entries.items():
        item = folder / (check_id(name) + ".json")
        exact_bytes(item, "recognized", value, protocol)
    return record


def measure(prepared, previous=None):
    start = perf_counter_ns()
    key = check_id(prepared["pin"])
    tasks = read_audio(PREPARED, key)
    stats = inventory(tasks)
    require(len(tasks) == SOURCE["target_rows"] == prepared["tasks"]
            and stats["turns"] == prepared["user_turns"]
            and all(prepared[k] == value for k, value in stats.items()), "asr_inputs")
    pilot = previous is None
    config = PLAN["asr"]
    require(config["device"] == "cpu" and config["threads"] == 1
            and config["compute_type"] == "int8", "asr_backend")
    selected = recognition.keys_for(tasks, True)
    if not pilot:
        destination = recognition.recognition_path(False)
        require(not destination.exists() and not destination.is_symlink(), "unexpected_cache")
        pending = [k for k in recognition.keys_for(tasks, False) if k not in selected]
        coverage = partition(tasks, selected, pending)
        frozen = checked_cache(tasks, key, previous, True)
    timing = recognition.run(key, pilot, previous, fresh=True)
    if pilot:
        recognized = recognition.read_asr(tasks, key, timing["pin"], True)
    else:
        recognized = checked_cache(tasks, key, timing["pin"], False)
        require(recognized["engine"] == frozen["engine"]
                and all(recognized["entries"][k] == v for k, v in frozen["entries"].items()), "changed_pilot")
        exact_bytes(recognition.recognition_path(True), "asr", frozen, checkpoint(CONFIG))
    cost = audio_cost(tasks, recognized, pilot)
    elapsed = perf_counter_ns() - start
    require(cost["work"]["unique"] == timing["unique_clips"] and cost["work"]["frames"] == timing["frames"]
            and elapsed >= timing["stage_ns"] >= timing["computed_ns"] + timing["model_load_ns"]
            and timing["model_load_ns"] > 0, "timing")
    result = {**timing, "total_ns": elapsed, "cost": cost}
    if pilot:
        result["forecast"] = estimate_remaining(tasks, selected, recognized["entries"], elapsed,
                                                 timing["model_load_ns"])
    else:
        result["coverage"] = coverage
    return result


def main():
    from .stages import guard_receipt

    parser = argparse.ArgumentParser()
    parser.add_argument("--preparation-registry", required=True)
    parser.add_argument("--preparation-receipt", required=True)
    parser.add_argument("--pilot-registry")
    parser.add_argument("--pilot-receipt")
    args = parser.parse_args()
    require(bool(args.pilot_registry) == bool(args.pilot_receipt), "incomplete_pilot_binding")
    offline()
    with silent_runtime():
        receipt = guard_receipt("prepare-history", args.preparation_registry, args.preparation_receipt)
        previous = None
        if args.pilot_registry:
            pilot = guard_receipt("pilot-asr", args.pilot_registry, args.pilot_receipt)
            previous = check_id(pilot["report"]["pin"])
        result = measure(receipt["report"], previous)
    show(result)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        reason = str(error) if isinstance(error, Rejected) else type(error).__name__
        show({"rejected": reason if re.fullmatch("[A-Za-z0-9_]+", reason) else "unclassified"})
        raise SystemExit(1) from None
