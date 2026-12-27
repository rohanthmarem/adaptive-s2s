from __future__ import annotations

import json
from collections import Counter

from decode_opening_clock import Trial
from decode_opening_data import PANELS, SOURCE, UPSTREAM, lines, load, read
from decode_release_data import PROTOCOL as RELEASE
from decode_release_data import ROOT, sources
from spoken_reasoning import digest, encode
from synthesis_schedule import key

DEST = ROOT / "experiments/decode/word"
PROTOCOL = DEST / "protocol.json"
OLD = RELEASE.parent
M5 = ROOT / "experiments/synthesis/m5.json"
SLOW = ROOT / "experiments/synthesis/replay.jsonl"
PROFILE = ROOT / "out/synthesis/runtime_2026-12-26_02-09-08_918.json"
SCENES = ("development", "held", "reuse", "diagnostic", "slow")
LEGACY = {
    "protocol.json": "2247acdd520827f59840b85405acdb4f0880c3cf6947b58b309880219e7dbdac",
    "results.json": "239397a247f7ed981af4b9bc2cfdba8f824a473e12bbce6580ba0a0818e93177",
}


def replay_rows(panel):
    if panel == "reuse":
        return load("held", "reuse")
    if panel != "slow":
        return load(panel)
    directory = SOURCE / "pacedslow4"
    records = lines(SLOW)
    traces = {r["id"]: r | {"suite": "q4_public"} for r in records}
    result = []
    for info in read(directory / "details-0-0-asr.json"):
        if info["arm"] != "current":
            continue
        name = info["id"]
        archived = read(directory / "current" / (name + ".json"))
        result.append(Trial.load(info, None, traces.pop(name), archived))
    if traces or len(records) != len(result) or len(result) != 6:
        raise ValueError("Incomplete public Q4 panel")
    return result


def prior():
    if any(digest(OLD / name) != sha for name, sha in LEGACY.items()):
        raise ValueError("Frozen release study differs")
    previous = read(OLD / "results.json")
    ledger = OLD / "held.jsonl"
    if digest(ledger) != previous["held_sha256"] or sources() != read(RELEASE)["origins"]:
        raise ValueError("Changed input ledger or source")
    bounds = [row["lead"]["body_bound_ms"] for row in lines(ledger) if "body_bound_ms" in row["lead"]]
    lead = previous["panels"]["held"]["arms"]["lead"]
    if len(bounds) != 30 or sum(t > 0 for t in bounds) != lead["body_starts_after_original_word"]:
        raise ValueError("The previous body delay diagnostic does not reproduce")
    windows = read(UPSTREAM)["runs"]["probe4"]["arms"]
    return {
        "release": LEGACY | {"held.jsonl": digest(ledger)},
        "old_body_delay_ms_positive_is_later": {
            "later": sum(t > 0 for t in bounds),
            "not_later_lower_bound_only": sum(t <= 0 for t in bounds),
            "maximum": max(bounds),
            "minimum": min(bounds),
            "ignore_inverted_earlier_later_best_worst_keys_in": "panels.held.arms.lead.earliest_body_minus_original_word_ms",
        },
        "window_controls": {
            k: {"max_duration_drift_ms": v["quality"]["max_duration_delta_ms"], "wer_pct": v["asr"]["word_error_pct"]}
            for k, v in windows.items()
        },
    }


def profile():
    reductions = []
    runs = []
    with PROFILE.open() as stream:
        for line in stream:
            if '"model_run"' in line:
                r = json.loads(line.rstrip(", \n"))
                runs.append((r["ts"], r["dur"]))
            if "/decoder/decoder/generator/" not in line or "ReduceMean" not in line:
                continue
            node = json.loads(line.rstrip(", \n"))
            args = node["args"]
            if args["op_name"] != "ReduceMean":
                continue
            a, b = (args[k][0]["float"] for k in ("input_type_shape", "output_type_shape"))
            if len(a) == 3 and a[-1] > 1 and b == [*a[:-1], 1]:
                reductions.append((node["ts"] + node["dur"], a[-1], node["name"]))
    result = []
    for start, duration in runs:
        live = [r for r in reductions if start <= r[0] <= start + duration]
        stop, _, name = max(live)
        result.append(
            {
                "original_onnx_run_ms": duration / 1000,
                "generator_time_axis_reductions": len(live),
                "length_counts": dict(Counter(str(r[1]) for r in live)),
                "last": name,
                "remaining_ms_in_this_operator_order": (start + duration - stop) / 1000,
            }
        )
    if len(result) != 2 or not all(r["generator_time_axis_reductions"] for r in result):
        raise ValueError("Missing archived global vocoder reduction profile")
    return result


def inputs():
    if digest(SLOW) != read(ROOT / "experiments/synthesis/pacing_protocol.json")["design"]["slow"]["sha256"]:
        raise ValueError("Public Q4 trace mismatch")
    slow = SOURCE / "pacedslow4"
    if read(slow / "config.json") != read(UPSTREAM)["runs"]["pacedslow4"]["config"]:
        raise ValueError("Unmatched slow playback observer")
    provenance = {}
    for folder in [*PANELS.values(), "pacedslow4"]:
        for arm in ["current", "reuse"] if folder == PANELS["held"] else ["current"]:
            files = sorted((SOURCE / folder / arm).glob("*.json"))
            provenance[f"{folder}/{arm}"] = key(encode({p.name: [digest(p), read(p)["pcm_sha256"]] for p in files}))
    files = [
        M5,
        SLOW,
        PROFILE,
        PROFILE.with_name("op_profile.py"),
        slow / "config.json",
        slow / "details-0-0-asr.json",
        ROOT / "scripts/decode_opening_report.py",
        ROOT / "scripts/decode_opening_draft.py",
        ROOT / "scripts/decode_opening_policy.py",
        ROOT / "scripts/decode_opening_freeze.py",
        ROOT / "scripts/guard_spoken_reasoning.py",
        ROOT / "scripts/spoken_reasoning.py",
        ROOT / "scripts/synthesis_focus_guard.py",
        ROOT / "scripts/build_synthesis_cpu.py",
        ROOT / "scripts/benchmark_synthesis_stream.py",
        ROOT / "scripts/evaluate_synthesis_stream.py",
        ROOT / "scripts/benchmark_synthesis_pacing.py",
        *(ROOT / f"scripts/decode_word_{name}.py" for name in ("clock", "audio", "data", "study")),
        ROOT / "tests/test_decode_word.py",
    ]
    return {
        "archive": provenance,
        "identities": {str(p.relative_to(ROOT)): digest(p) for p in files},
        "previous": prior(),
        "original_onnx_profile_not_accelerate": profile(),
        "recovery": read(M5)["stress"]["final"],
        "long_clip_stress": read(M5)["stress"]["phase_repeat"]["observations"]["333824"]["variants"]["candidate"],
    }
