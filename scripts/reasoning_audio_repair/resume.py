from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from . import prefix, recognition
from .audio_only import read_audio
from .common import (
    CONFIG, PLAN, Rejected, check_id, checkpoint, encoded, offline, pin, require, seal, sha, show, write_once,
)
from .cost import audio_cost, workload
from .measure_asr import silent_runtime
from .timing_checks import check_cost, check_pilot


def verified_engine(prepared_pin, pilot_pin):
    config = PLAN["asr"]
    require(config["device"] == "cpu" and config["threads"] == 1 and config["compute_type"] == "int8", "cpu_asr")
    path = Path(recognition.__file__)
    packages = ("faster-whisper", "ctranslate2", "soxr", "numpy", "tokenizers")
    engine = {"settings": config, "prepared": prepared_pin,
              "software": {p: recognition.version(p) for p in packages},
              "projection": checkpoint(path.with_name("audio_only.py")), "source": checkpoint(path),
              "pcm": checkpoint(path.with_name("pcm.py")), "riff": checkpoint(path.with_name("riff.py"))}
    staged, _ = prefix.envelope(recognition.recognition_path(True), "asr", checkpoint(CONFIG), pilot_pin)
    require(staged.startswith(b'{"engine":' + encoded(engine) + b',"entries":{'), "asr_engine_changed")
    return engine


def split(tasks, frozen):
    first = recognition.keys_for(tasks, True)
    order = recognition.keys_for(tasks, False)
    more = [key for key in order if key not in first]
    reused = recognition.speech_refs(tasks, first)
    remaining = recognition.speech_refs(tasks, more)
    position = frozen["partial"]["work"]["unique"]
    keys = list(remaining)
    for name, group in (("pilot", reused), ("partial", {k: remaining[k] for k in keys[:position]})):
        require(workload(group) == frozen[name]["work"], "carried_coverage")
    pending = {k: remaining[k] for k in keys[position:]}
    require(pending and workload(pending) == frozen["pending"], "remaining_coverage")
    return [*reused, *keys[:position]], pending


def append_one(path, model, clip, digest):
    require(not path.exists() and not path.is_symlink(), "unexpected_entry")
    start = time.perf_counter_ns()
    signal = recognition.speech16(clip)
    ready = time.perf_counter_ns()
    value = recognition.transcribe(model, signal, PLAN["asr"])
    end = time.perf_counter_ns()
    require(type(value) is str and start < ready < end, "asr_measurement")
    return seal(path, "recognized", {"clip": clip, "engine": digest, "text": value, "elapsed_ns": end - start,
                                     "input_ns": ready - start, "recognition_ns": end - ready})


def assemble(tasks, prepared_pin, pilot_pin, engine, frozen, written):
    carried, pending = split(tasks, frozen)
    require(list(written) == list(pending), "wrong_order")
    digest = pin(engine)
    folder = recognition.WORK / "asr" / digest
    require(folder.resolve() == recognition.WORK.resolve() / "asr" / digest, "cache_redirect")
    refs = recognition.speech_refs(tasks, recognition.keys_for(tasks, False))
    require({item.name for item in folder.iterdir()} == {key + ".json" for key in refs}, "incomplete_cache")
    protocol = checkpoint(CONFIG)
    prefix.envelope(recognition.recognition_path(True), "asr", protocol, pilot_pin)
    raw, entries, hashes = {}, {}, {}
    total_bytes = 0
    for key, clip in refs.items():
        path = folder / (key + ".json")
        raw[key], hashes[key] = prefix.envelope(path, "recognized", protocol, written.get(key))
        total_bytes += len(raw[key])
        require(total_bytes <= 16 * 1024**2, "oversized_manifest")
        before, during = prefix.clocks(raw[key], clip, digest)
        entries[key] = {"clip": clip, "input_ns": before, "recognition_ns": during, "elapsed_ns": before + during}
    preserved = [[key, hashes[key]] for key in carried]
    require(pin([prepared_pin, pilot_pin, digest, preserved]) == frozen["pin"], "changed_carried_entries")
    joined = b",".join(encoded(key) + b":" + raw[key] for key in sorted(raw))
    body = (b'{"engine":' + encoded(engine) + b',"entries":{' + joined
            + b'},"pilot":false,"prepared":' + encoded(prepared_pin) + b"}")
    base = b'{"body":' + body + b',"kind":"asr","protocol":' + encoded(protocol)
    key = sha(base + b"}")
    payload = base + b',"sha256":' + encoded(key) + b"}\n"
    require(len(payload) <= 16 * 1024**2, "oversized_manifest")
    return key, payload, entries


def check_result(result, prepared, pilot, frozen):
    check_pilot(pilot, prepared)
    prefix.check_prefix(frozen, pilot)
    require(result["prefix"] == frozen["pin"] and result["pin"] != pilot["pin"], "manifest_scope")
    groups = (frozen["pilot"], frozen["partial"])
    carried = sum(group["work"]["unique"] for group in groups)
    timing = {k: v for k, v in result.items() if k not in ("prefix", "new")}
    previous = sum(group["input_ns"] + group["recognition_ns"] for group in groups)
    total = check_cost(timing, prepared["tasks"], carried, previous)
    new = result["new"]
    fields = ("input_ns", "recognition_ns")
    require(set(new) == {"work", *fields} and new["work"] == frozen["pending"]
            and all(type(new[k]) is int and new[k] > 0 for k in fields)
            and new["input_ns"] + new["recognition_ns"] == timing["computed_ns"], "new_clock")
    require(total["unique"] == prepared["unique"] == carried + new["work"]["unique"]
            and total["frames"] == prepared["frames"]
            and abs(total["seconds"] * 1000 - prepared["duration_ms"]) <= 0.500001
            and set(total["rates"]) == set(prepared["rates"]), "resume_coverage")
    for rate, totals in total["rates"].items():
        for key in ("turns", "frames", "windows"):
            require(sum(group["work"]["rates"].get(rate, {}).get(key, 0) for group in (*groups, new))
                    == totals[key], "rate_coverage")
    phases = result["cost"]["phase_by_rate"]
    for field in fields:
        require(sum(group[field] for group in (*groups, new)) == sum(row[field] for row in phases.values()),
                "resume_phases")
    require(frozen["coverage"]["unique_pcm"] <= result["cost"]["unique_pcm_with_rate"] <= total["unique"],
            "resume_pcm")


def resume(prepared, pilot, frozen):
    start = time.perf_counter_ns()
    check_pilot(pilot, prepared)
    require(prefix.inspect(prepared, pilot) == frozen, "prefix_changed")
    key, old = prepared["pin"], pilot["pin"]
    tasks = read_audio(recognition.PREPARED, key)
    carried, pending = split(tasks, frozen)
    engine = verified_engine(key, old)
    digest = pin(engine)
    folder = recognition.WORK / "asr" / digest
    stage = time.perf_counter_ns()
    model = recognition.recognizer(PLAN["asr"])
    load_ns = time.perf_counter_ns() - stage
    written = {}
    for identifier, clip in pending.items():
        require(folder.resolve() == recognition.WORK.resolve() / "asr" / digest, "cache_redirect")
        written[identifier] = append_one(folder / (identifier + ".json"), model, clip, digest)
    final, payload, entries = assemble(tasks, key, old, engine, frozen, written)
    result = {"pin": final, "prefix": frozen["pin"], "unique_clips": len(entries), "cached_clips": len(carried),
              "frames": sum(entry["clip"]["frames"] for entry in entries.values()), "model_load_ns": load_ns,
              "asr_ns": sum(entry["elapsed_ns"] for entry in entries.values()),
              "computed_ns": sum(entries[k]["elapsed_ns"] for k in pending),
              "new": {"work": workload(pending), "input_ns": sum(entries[k]["input_ns"] for k in pending),
                      "recognition_ns": sum(entries[k]["recognition_ns"] for k in pending)},
              "cost": audio_cost(tasks, {"entries": entries}, False)}
    result["stage_ns"] = time.perf_counter_ns() - stage
    result["total_ns"] = time.perf_counter_ns() - start
    check_result(result, prepared, pilot, frozen)
    path = recognition.recognition_path(False)
    require(not path.exists() and not path.is_symlink(), "existing_full_result")
    write_once(path, payload)
    prefix.local_file(path)
    require(path.read_bytes() == payload, "manifest_bytes")
    result["stage_ns"] = time.perf_counter_ns() - stage
    result["total_ns"] = time.perf_counter_ns() - start
    check_result(result, prepared, pilot, frozen)
    return result


def main():
    from .stages import guard_receipt

    roles = {"preparation": "prepare-history", "pilot": "pilot-asr", "prefix": "prefix"}
    parser = argparse.ArgumentParser()
    for role in roles:
        parser.add_argument("--" + role + "-registry", required=True)
        parser.add_argument("--" + role + "-receipt", required=True)
    options = vars(parser.parse_args())
    offline()
    with silent_runtime():
        reports = [guard_receipt(stage, options[role + "_registry"], check_id(options[role + "_receipt"]))["report"]
                   for role, stage in roles.items()]
        result = resume(*reports)
    show(result)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        reason = str(error) if isinstance(error, Rejected) else type(error).__name__
        show({"rejected": reason if re.fullmatch("[A-Za-z0-9_]+", reason) else "unclassified"})
        raise SystemExit(1) from None
