from __future__ import annotations

from math import ceil, fsum, isfinite
from statistics import median

from .common import PLAN, require
from .recognition import keys_for, speech_refs


def times(samples, *, signed=False):
    require(all(type(t) in (int, float) and isfinite(t) and (signed or t >= 0) for t in samples), "timing")
    if not samples:
        return {"count": 0}
    ordered = sorted(samples)
    return {"count": len(samples), "mean": fsum(samples) / len(samples), "p50": median(samples),
            "p95": ordered[(95 * len(samples) - 1) // 100], "max": ordered[-1]}


def workload(clips):
    rates = {}
    for clip in clips.values():
        rate = clip["rate"]
        row = rates.setdefault(str(rate), {"turns": 0, "frames": 0, "windows": 0})
        row["turns"] += 1
        row["frames"] += clip["frames"]
        row["windows"] += (clip["frames"] + 30 * rate - 1) // (30 * rate)
    for rate, row in rates.items():
        row["seconds"] = row["frames"] / int(rate)
    return {"unique": len(clips), "frames": sum(v["frames"] for v in rates.values()),
            "seconds": fsum(v["seconds"] for v in rates.values()),
            "nominal_30s_windows": sum(v["windows"] for v in rates.values()), "rates": rates}


def estimate_remaining(tasks, selected, entries, pilot_wall_ns, load_ns):
    pilot = speech_refs(tasks, selected)
    require(set(pilot) == set(entries) and pilot and 0 < len(selected) < len(tasks), "pilot_scope")
    refs = speech_refs(tasks, tasks)
    remaining = {k: v for k, v in refs.items() if k not in pilot}
    known = workload(pilot)
    todo = workload(remaining)
    input_time = sum(item["input_ns"] for item in entries.values())
    engine = sum(item["recognition_ns"] for item in entries.values())
    work = input_time + engine
    require(0 < work and 0 < load_ns and pilot_wall_ns >= work + load_ns, "pilot_timer")
    ratios = {k: todo[k] / known[k] for k in ("seconds", "unique", "nominal_30s_windows")}
    ratios["dialogues"] = (len(tasks) - len(selected)) / len(selected)
    observed, missing = {}, 0
    for item in entries.values():
        rate = str(item["clip"]["rate"])
        observed[rate] = observed.get(rate, 0) + item["input_ns"]
    prep = 0.0
    for rate, row in todo["rates"].items():
        if rate in observed:
            cost_per_frame = observed[rate] / known["rates"][rate]["frames"]
        else:
            missing += row["turns"]
            cost_per_frame = input_time / known["frames"]
        prep += cost_per_frame * row["frames"]
    predicted = {key: work * ratio / 1e9 for key, ratio in ratios.items()}
    for key in ("seconds", "nominal_30s_windows"):
        predicted["rate_and_" + key] = (prep + engine * ratios[key]) / 1e9
    overhead = (load_ns + (pilot_wall_ns - work - load_ns) * len(refs) / len(pilot)) / 1e9
    return {"work": todo, "remaining_dialogues": len(tasks) - len(selected), "unseen_rate_clips": missing,
            "estimated_input_s": prep / 1e9, "estimated_work_s": predicted, "estimated_overhead_s": overhead,
            "reserved_s": ceil(1.5 * (max(predicted.values()) + overhead)) + 10}


def audio_cost(tasks, recognition, pilot):
    keys = keys_for(tasks, pilot)
    refs = speech_refs(tasks, keys)
    entries = recognition["entries"]
    require(set(refs) == set(entries), "asr_timing_join")
    require(all(entries[k]["clip"] == clip for k, clip in refs.items()), "duration_join")
    for entry in entries.values():
        require(all(type(entry[k]) is int and entry[k] >= 0 for k in ("input_ns", "recognition_ns", "elapsed_ns"))
                and entry["elapsed_ns"] == entry["input_ns"] + entry["recognition_ns"], "timing_parts")
    workload_stats = workload(refs)
    require(workload_stats["seconds"] > 0, "duration")
    seconds = sum(row["elapsed_ns"] for row in entries.values()) / 1e9
    recognition_s = sum(row["recognition_ns"] for row in entries.values()) / 1e9
    final = [entries[tasks[key]["audio"][-1]["sha256"]]["elapsed_ns"] / 1e6 for key in keys]
    phase_by_rate = {}
    for entry in entries.values():
        rate = str(entry["clip"]["rate"])
        group = phase_by_rate.setdefault(rate, {"input_ns": 0, "recognition_ns": 0})
        group["input_ns"] += entry["input_ns"]
        group["recognition_ns"] += entry["recognition_ns"]
    return {
        "dialogues": len(keys),
        "turns": sum(len(tasks[k]["audio"]) for k in keys),
        "work": workload_stats,
        "phase_by_rate": phase_by_rate,
        "unique_pcm_with_rate": len({(r["rate"], r["pcm_sha256"]) for r in refs.values()}),
        "read_check_resample_seconds": sum(row["input_ns"] for row in entries.values()) / 1e9,
        "recognition_seconds": recognition_s,
        "total_clip_seconds": seconds,
        "real_time_factor": seconds / workload_stats["seconds"],
        "recognition_real_time_factor": recognition_s / workload_stats["seconds"],
        "duration_s": times([r["frames"] / r["rate"] for r in refs.values()]),
        "input_ms": times([entry["input_ns"] / 1e6 for entry in entries.values()]),
        "recognition_ms": times([entry["recognition_ns"] / 1e6 for entry in entries.values()]),
        "per_clip_ms": times([entry["elapsed_ns"] / 1e6 for entry in entries.values()]),
        "final_clip_ms": times(final),
    }


def answer_cost(outputs):
    measured = [item for item in outputs if item["reason"] != "overflow"]
    prompt = [item["prompt_tokens"] for item in outputs]
    first = [item["first_s"] for item in measured]
    elapsed = [item["elapsed_s"] for item in measured]
    require(all(0 <= a <= b for a, b in zip(first, elapsed, strict=True)), "timer_order")
    require(all(len(item["tokens"]) > 0 for item in measured), "missing_first_token")
    suffix = sum(len(item["tokens"]) - 1 for item in measured)
    suffix_time = fsum(b - a for a, b in zip(first, elapsed, strict=True))
    return {
        "requests": len(outputs),
        "timed": len(measured),
        "prompt_tokens": times(prompt),
        "generated_including_stop": times([len(item["tokens"]) for item in measured]),
        "engine_first_ms": times([t * 1e3 for t in first]),
        "engine_total_ms": times([t * 1e3 for t in elapsed]),
        "engine_seconds": fsum(elapsed),
        "subsequent_tokens_s": suffix / suffix_time if suffix_time else None,
    }


def generation_cost(record):
    batches = list(record["tasks"].values())
    result = {"all": answer_cost([r["output"] for batch in batches for r in batch.values()])}
    if not record["pilot"]:
        for arm in PLAN["arms"]:
            result[arm] = answer_cost([batch[arm]["output"] for batch in batches])
        for view in ("asr", "reference"):
            pairs = [(batch[view + "_history"]["output"], batch[view + "_current"]["output"])
                     for batch in batches]
            valid = [(long, short) for long, short in pairs
                     if long["reason"] != "overflow" and short["reason"] != "overflow"]
            result[view + "_paired_ms"] = {
                "total": len(pairs),
                "timed": len(valid),
                **{label: times([(a[k] - b[k]) * 1000 for a, b in valid], signed=True)
                   for label, k in (("first", "first_s"), ("total_time", "elapsed_s"))},
            }
    return result
