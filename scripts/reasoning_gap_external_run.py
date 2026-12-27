import json
import time
from collections import defaultdict

import numpy as np
from reasoning_gap_data import fingerprint, require, write_json
from reasoning_gap_external_audio import PACKET, POST, TICK, waveform
from reasoning_gap_external_clock import audit_clock
from reasoning_gap_external_data import AUDIT, committed, inventory, verify
from reasoning_gap_external_gate import Gate, decode_vad
from reasoning_gap_external_store import (
    Timing,
    check_scripts,
    histogram,
    path,
    provenance,
    read,
)
from reasoning_gap_trigger import FIRST


def gate_prefix(trace, packets):
    n = sum(stop + FIRST <= packets for stop in trace["stops"])
    return {
        "vad": decode_vad(trace["vad"])[:packets].tobytes(),
        "stops": trace["stops"][:n],
        "waits": {arm: values[:n] for arm, values in trace["waits"].items()},
        "releases": {
            arm: [v for v in times if v <= packets * 32]
            for arm, times in trace["releases_ms"].items()
        },
    }


def smart_prefix(trace, packets, n):
    return {
        "calls": [row for row in trace["smart_calls"] if row[1] <= packets],
        "matched_p": trace["matched_p"][:n],
        "releases": {
            arm: [v for v in times if v <= packets * 32]
            for arm, times in trace["releases_ms"].items()
        },
    }


def original_timing(timing, trace, packets):
    result = {}
    for name, values in timing.items():
        if name in {"silero", "smart_step"} or name.endswith("_total"):
            count = packets
        elif name in {"features", "encoder"}:
            count = packets * PACKET // TICK
        elif name == "smart_check":
            count = sum(c[1] <= packets for c in trace["smart_calls"])
        else:
            continue
        require(count <= len(values), "Missing callback costs")
        if count:
            result[name] = histogram(values[:count])
    return result


def forecast(kind, model, clip, run, pilot):
    audio = waveform(clip)
    short = None
    checks = {}
    if pilot:
        short = waveform(clip, postroll=0)
        np.testing.assert_array_equal(short, audio[: len(short)])
        checks["prefix_packets"] = len(short) // PACKET
    timing = defaultdict(list)
    parent = None
    if kind == "gate":
        trace, audit = model.infer(audio, timing, audit=pilot)
        checks.update(audit)
        if pilot:
            earlier, _ = model.infer(short, defaultdict(list))
            packets = earlier["packets"]
            require(
                gate_prefix(trace, packets) == gate_prefix(earlier, packets),
                "Gate saw postroll",
            )
    else:
        from reasoning_gap_external_smart import infer, replay

        gate = read("gate", clip, run, pilot)
        parent = gate["hash"]
        trace = replay(audio, gate["trace"], model, timing)
        checks.update(audit_clock(clip, gate["trace"], trace))
        if pilot:
            packets = len(short) // PACKET
            vad = decode_vad(gate["trace"]["vad"])[:packets]
            earlier = infer(short, vad, model.probability, defaultdict(list))
            n = len(earlier["matched_p"])
            require(
                smart_prefix(trace, packets, n) == smart_prefix(earlier, packets, n),
                "Smart saw postroll",
            )
            checks["prefix_smart_calls"] = len(earlier["smart_calls"])
    return {
        "kind": kind,
        "run": run,
        "key": clip.key,
        "pcm": clip.sha256,
        "hash": fingerprint(trace),
        "trace": trace,
        "checks": checks,
        "parent": parent,
        "timing": {
            name: histogram(measurements) for name, measurements in timing.items()
        },
        "original_timing": original_timing(
            timing, trace, (len(audio) - POST) // PACKET
        ),
    }


def replay(kind, pilot, until):
    begun = time.perf_counter()
    verify()
    committed(AUDIT)
    record = provenance()
    if not pilot:
        check_scripts(record)
    run = fingerprint(record)
    clips = [clip for clip in inventory() if not pilot or clip.pilot]
    if not pilot:
        for clip in clips:
            if clip.pilot:
                read(kind, clip, run, pilot=True)
    if kind == "gate":
        model = Gate()
    else:
        from reasoning_gap_external_smart import LocalSmart

        model = LocalSmart()
    loaded = time.perf_counter()
    timing = Timing()
    count = fresh = 0
    seconds = 0
    longest = 0
    for clip in clips:
        output = path(kind, clip, run, pilot)
        if output.exists():
            item = read(kind, clip, run, pilot)
        else:
            if time.time() + max(2.0, longest * 1.5) >= until:
                break
            at = time.perf_counter()
            item = forecast(kind, model, clip, run, pilot)
            write_json(output, item)
            longest = max(longest, time.perf_counter() - at)
            fresh += 1
            seconds += clip.us / 1e6
            if fresh % 250 == 0:
                print(f"{kind} {fresh} new, {count + 1}/{len(clips)} total", flush=True)
        timing.add(item["timing"])
        count += 1
    report = {
        "kind": kind,
        "pilot": pilot,
        "fresh": fresh,
        "complete": count,
        "target": len(clips),
        "new_audio_s": seconds,
        "load_s": loaded - begun,
        "work_s": time.perf_counter() - loaded,
        "max_item_s": longest,
        "pipeline_hash": run,
    }
    if pilot:
        report["timing"] = timing.stats()
    print(json.dumps(report), flush=True)
