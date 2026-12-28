from __future__ import annotations

import math
from statistics import mean

from .protocol import BLOCK, RATE, SPEC, TICK_MS


def at_or_after(value, phase=0):
    return math.ceil((value - phase) / TICK_MS) * TICK_MS + phase


def play(row, release, mode, phase_samples, early=None):
    times = row["timing"]
    n = row["audio"]["samples"]
    if early is None:
        early = row["early"]
        first = times["publish_ms"]
    else:
        first = times["first_call_ms"] if early else times["complete_ms"]
    prefix = row["audio"]["prefix_samples"] if early else n
    phase = phase_samples * 1000 / RATE
    wake = mode == "wake32" and prefix >= 900 * RATE // 1000

    def queued(t):
        return max(release, t) if wake or t <= release else at_or_after(t)

    start = at_or_after(queued(first), phase)
    stall = 0
    runway = None
    if early:
        need = prefix + row["audio"]["pause_samples"]
        deadline = start + (need // BLOCK) * TICK_MS
        available = queued(times["complete_ms"])
        runway = deadline - available
        if runway < 0:
            stall = round((at_or_after(available, phase) - start) * RATE / 1000) - need
    onset = row["audio"]["onset_sample"]
    added = stall if early and onset >= prefix + row["audio"]["pause_samples"] else 0
    return dict(first_ms=start - release, audible_ms=start - release + (onset + added) * 1000 / RATE,
                finished_ms=start - release + (n + stall) * 1000 / RATE, stall_samples=stall, runway_ms=runway)


def compare(a, b):
    first = max(r["timing"]["first_call_ms"] for r in (a, b))
    last = [r["timing"]["both_calls_ms"] for r in (a, b)]
    releases = {"before_first": 0, "after_second": max(last) + 32}
    if first < min(last):
        releases["between"] = (first + min(last)) / 2
    trials = {}
    for name, release in releases.items():
        entries = []
        for mode in SPEC["owner_modes"]:
            for offset in SPEC["virtual_phase_samples"]:
                pa, pb = [play(r, release, mode, offset) for r in (a, b)]
                shift = pa["first_ms"] - pb["first_ms"]
                exact = a["audio"]["played"] == b["audio"]["played"] and not (pa["stall_samples"] or pb["stall_samples"])
                alternate = []
                for trace in (a, b):
                    whole = play(trace, release, mode, offset, False)
                    split = play(trace, release, mode, offset, b["early"])
                    alternate.append(whole["first_ms"] - split["first_ms"])
                entries.append(dict(
                    target_shift_ms=shift if exact else None,
                    schedule_shift_ms=mean(alternate),
                    stalls=pa["stall_samples"] + pb["stall_samples"],
                    runway=pb["runway_ms"],
                    **{arm + "_" + k: x[k] for arm, x in (("A", pa), ("B", pb))
                       for k in ("first_ms", "audible_ms", "finished_ms")},
                ))
        results = {k: mean(e[k] for e in entries) for k in entries[0] if all(e[k] is not None for e in entries)}
        results.update(release_ms=release, phases=len(entries),
                       min_runway_ms=min((e["runway"] for e in entries if e["runway"] is not None), default=None),
                       max_stall_samples=max(e["stalls"] for e in entries),
                       max_abs_schedule_shift_ms=max(abs(e["schedule_shift_ms"]) for e in entries))
        trials[name] = results
    return trials
