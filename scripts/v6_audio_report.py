import hashlib
import json
import math
from collections import Counter
from statistics import mean

import numpy as np

from scripts import v6_prosem as ps

PLAN = ps.RESULTS / "audio_call_plan.json"
SPEC = json.loads(PLAN.read_bytes())
FIXED = SPEC["fixed"]
BOOT = SPEC["projection"]["boot"]
TIMEOUT = FIXED["timeout_s"]
RATE = FIXED["output_rate"]


def fingerprint(audio):
    return hashlib.sha256(audio.tobytes()).hexdigest()


def seconds(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative duration")
    return value


def failed(reason, *, limited=False):
    return {
        "ok": False,
        "reason": reason,
        "endpoint": TIMEOUT,
        "voice": TIMEOUT,
        "limited": limited,
    }


def measure(summary, requests, traces, user, wav):
    if any(a.ndim != 1 or not np.isfinite(a).all() for a in (user, wav)):
        raise ValueError("Expected finite mono waveforms")
    events = summary["events"]
    history = summary["history"]
    if any(item.get("cue_suffix") for item in [*history, *events]):
        raise ValueError("Textual affect hint in an audio-only control")
    ends = [e for e in events if e["type"] == "endpoint"]
    limited = any(r.get("limited", False) for r in requests)
    if len(ends) != 1 or len(requests) != 1 or any(e["type"] == "barge_in" for e in events):
        return failed("segmentation", limited=limited)
    r = requests[0]
    if not traces and r["status"] == "invalid_input":
        return failed("invalid_input")
    if len(traces) != 1:
        raise ValueError("Missing generation record")
    trace = traces[0]
    n = r["input_samples"]
    ticks = n // FIXED["tick"]
    step = FIXED["stride"]
    no_audio = r["control"] == "text"
    if (
        trace["n"] != n
        or ticks < 1
        or r["ignored_tail_samples"] != (0 if no_audio else n % FIXED["tick"])
        or r["audio_tokens"] != (0 if no_audio else (ticks + step - 1) // step)
        or r["backend"] != FIXED["backend"]
    ):
        raise ValueError("Unexpected input clock or generation backend")
    streaming = [s for s in summary["streaming_turns"] if s["status"] == "ok"]
    exact = False
    if len(streaming) == 1:
        stream = streaming[0]
        start = stream["start_sample"]
        if (
            start < 0
            or start >= len(user)
            or stream["received"] != n
            or stream["consumed"] != n
            or start + n > len(user) + TIMEOUT * FIXED["rate"]
        ):
            raise ValueError("Different recognized and generated spans")
        actual = user[start : start + n]
        whole = np.pad(actual, (0, n - len(actual)))
        if fingerprint(whole) != trace["samples"]:
            raise ValueError("Reply did not use the original waveform")
        exact = True
    elif len(streaming) > 1:
        return failed("segmentation", limited=limited)
    elif r["tick_source"] == "shared":
        raise ValueError("Shared an unsuccessful recognition")
    if not isinstance(ends[0]["heard"], str) or not ends[0]["heard"].strip():
        raise ValueError("Missing final transcript")
    report = {
        "exact_pcm": exact,
        "samples": trace["samples"],
        "tokens": trace["tokens"],
        "slots": trace["slots"],
        "prompt": trace["prompt"],
        "heard": ps.sha(ends[0]["heard"]),
        "tick_source": r["tick_source"],
        "audio_tokens": r["audio_tokens"],
        "n": n,
        "encoder": seconds(r["encoder_seconds"]),
        "decoder": seconds(r["forward_seconds"]),
        "first_token": seconds(r["first_token_seconds"]),
        "tts": sum(seconds(t["seconds"]) for t in summary["timings"] if t["kind"] == "tts"),
    }
    marks = summary["endpoint_to_audio_s"]
    voices = summary["last_voice_to_audio_s"]
    occupied = np.flatnonzero(np.abs(wav) > 1e-4)
    if (
        limited
        or r["status"] != "spoken_candidate"
        or len(marks) != 1
        or len(voices) != 1
        or [row["role"] for row in history] != ["user", "assistant"]
        or not history[-1]["text"].strip()
        or not len(occupied)
    ):
        return (
            failed(
                r["status"] if r["status"] != "spoken_candidate" else "unplayed", limited=limited
            )
            | report
        )
    endpoint = seconds(marks[0])
    voice = seconds(voices[0])
    enqueue = seconds(ends[0]["t"])
    onset = int(occupied[0]) / RATE - enqueue
    if history[0]["text"] != ends[0]["heard"] or voice < endpoint or onset < -0.032:
        raise ValueError("Invalid transcript or playback clock")
    if max(onset, endpoint) > TIMEOUT or occupied[-1] >= len(wav) - RATE * 0.032:
        return failed("playback_limit") | report
    return report | {
        "ok": True,
        "limited": False,
        "endpoint": endpoint,
        "voice": voice,
        "onset": onset,
        "text": ps.sha(history[-1]["text"]),
        "audio": fingerprint(wav[occupied[0] : occupied[-1] + 1]),
    }


def effect(delta, actors):
    groups = np.unique(actors)
    index = np.asarray(actors)
    counts = np.asarray([(index == g).sum() for g in groups])
    totals = np.asarray([delta[index == g].sum() for g in groups])
    rng = np.random.default_rng(BOOT["seed"])
    draws = rng.integers(len(groups), size=(BOOT["draws"], len(groups)))
    changes = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "delta": float(delta.mean()),
        "ci": np.quantile(changes, [0.025, 0.975]).tolist(),
        "actor_win_tie_loss": [int(f(totals, 0).sum()) for f in (np.less, np.equal, np.greater)],
    }


def compare(left, right, actors):
    if (
        not len(left) == len(right) == len(actors) == SPEC["cohort"]["clips"]
        or len(set(actors)) != SPEC["cohort"]["speakers"]
    ):
        raise ValueError("Missing paired playback measurements")
    result = {}
    for k in ("endpoint", "voice"):
        delta = np.asarray([a[k] - b[k] for a, b in zip(left, right, strict=True)])
        result[k] = effect(delta, actors)
    valid = [(a, b) for a, b in zip(left, right, strict=True) if a["ok"] and b["ok"]]
    exact = [(a, b) for a, b in valid if a["samples"] == b["samples"] and a["heard"] == b["heard"]]
    for k in ("samples", "tokens", "text", "audio", "slots", "heard", "prompt"):
        result["same_" + k] = sum(a[k] == b[k] for a, b in valid)
    result["valid"] = len(valid)
    result["matched"] = len(exact)
    result["matched_same_tokens"] = sum(a["tokens"] == b["tokens"] for a, b in exact)
    result["matched_same_slots"] = sum(a["slots"] == b["slots"] for a, b in exact)
    return result


def clock(values):
    a = list(values)
    return (
        None
        if not a
        else {
            "n": len(a),
            "mean": mean(a),
            "median": float(np.median(a)),
            "p95": float(np.quantile(a, 0.95)),
            "max": max(a),
        }
    )


def summarize(rows):
    valid = [r for r in rows if r["ok"]]
    played = (
        "endpoint",
        "voice",
        "onset",
        "encoder",
        "first_token",
        "decoder",
        "tts",
        "audio_tokens",
    )
    return {
        "n": len(rows),
        "valid": len(valid),
        "failures": dict(Counter(r["reason"] for r in rows if not r["ok"])),
        "limited": sum(r["limited"] for r in rows),
        "audited_pcm": sum(r.get("exact_pcm", False) for r in rows),
        "fallback_asr": sum(r.get("exact_pcm") is False for r in rows),
        "routes": dict(Counter(r["tick_source"] for r in rows if "tick_source" in r)),
        "capped": {k: clock(r[k] for r in rows) for k in ("endpoint", "voice")},
        "played": {k: clock(r[k] for r in valid) for k in played},
        "wall": clock(r["wall"] for r in rows if "wall" in r),
        "process_rss_mib": clock(r["rss_mib"] for r in rows if "rss_mib" in r),
        "cold_processes": sum(r.get("cold", False) for r in rows),
    }


def contrasts(table, actors):
    projection = SPEC["projection"]
    if set(table) != set(projection["playback"]):
        raise ValueError("Need every replay arm")
    arms = {k: summarize(rows) for k, rows in table.items()}
    reference = "endpoint_float"
    active = "stream_int8"
    replay = "replay_int8"
    effects = {
        f"{a}-{b}": compare(table[a], table[b], actors)
        for a, b in [
            (active, reference),
            (active, replay),
            (replay, reference),
            (reference, "zero"),
            (reference, "text"),
        ]
    }
    primary = effects[f"{active}-{reference}"]
    repeat = effects[f"{active}-{replay}"]
    left, base = arms[active], arms[reference]
    count = SPEC["cohort"]["clips"]
    if any(
        k not in expected
        for name, expected in [
            (active, {"shared", "fallback"}),
            (replay, {"replay"}),
            (reference, {"endpoint"}),
            ("zero", {"endpoint"}),
            ("text", {"text"}),
        ]
        for k in arms[name]["routes"]
    ):
        raise ValueError("Wrong feature path")
    checks = {
        "reuse_all_valid_streams": left["routes"].get("shared", 0) == left["audited_pcm"] > 0,
        "no_increase_in_limited_or_empty_turns": left["limited"] <= base["limited"]
        and left["valid"] >= base["valid"],
        "same_tokens_at_least_95pct": primary["same_tokens"] >= 0.95 * count,
        "latency_delta_upper95_below_zero": primary["endpoint"]["ci"][1] < 0,
        "stream_and_replay_int8_exact_tokens_every_identical_valid_input": repeat["matched"]
        == repeat["matched_same_tokens"]
        > 0,
    }
    if list(checks) != SPEC["gate"]:
        raise ValueError("Playback gates changed")
    return {
        "arms": arms,
        "contrasts": effects,
        "checks": checks,
        "pass": all(checks.values()),
        "full_int8_match": all(
            repeat[k] == count for k in ("matched", "same_prompt", "same_slots", "same_tokens")
        ),
    }
