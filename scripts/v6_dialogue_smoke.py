from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import wave
from itertools import pairwise
from pathlib import Path

from scripts.v6_cache import digest

ROOT = Path("out/encoder_v6/delivery/dialogue")
RECORD = Path("experiments/encoder_v6/dialogue_smoke.json")
SAME = (
    "pcm",
    "heard",
    "answer",
    "input_samples",
    "bridge_sha",
    "start",
    "generated_count",
    "history_exchanges",
    "prompt_tokens",
    "audio_tokens",
    "arm",
    "ignored_tail_samples",
)
CLIPS = ("TSI_HAP", "IWW_SAD", "DFA_NEU")
RATE = 24000


def pcm(path, rate):
    with wave.open(str(path)) as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, rate, 2):
            raise ValueError("Unexpected recording format")
        data = array.array("h", f.readframes(f.getnframes()))
        if len(data) != f.getnframes() or not any(data):
            raise ValueError("Missing or silent recording")
        return data


def segments(path, edges):
    samples = pcm(path, RATE)
    if len(edges) < 2 or edges[0] < 0 or any(samples[: edges[0]]) or edges[-1] >= len(samples):
        raise ValueError("Unassigned playback samples")
    summary = []
    for a, b in zip(edges, [*edges[1:], len(samples)], strict=True):
        chunk = samples[a:b]
        if a >= b or not any(chunk):
            raise ValueError("Missing turn audio")
        i = next(i for i, v in enumerate(chunk) if v)
        j = next(i for i, v in enumerate(reversed(chunk)) if v)
        body = chunk[i : len(chunk) - j]
        summary.append(
            {
                "sha256": hashlib.sha256(body).hexdigest(),
                "samples": len(body),
                "leading": i,
                "trailing": j,
                "peak": max(map(abs, body)),
            }
        )
    return summary


def split_samples(events):
    edges = []
    for event in events:
        if not all(math.isfinite(event[key]) and event[key] >= 0 for key in ("t", "wall")):
            raise ValueError("Invalid endpoint time")
        edges.append(round(max(event["t"], event["wall"]) * RATE))
    return edges


def after_cut(boundary, sound, event):
    stop = (boundary - sound["trailing"]) / RATE
    return {
        "detection_lag_s": event["wall"] - event["t"],
        "last_active_s": stop,
        "overrun_s": max(0, stop - event["t"]),
        "ended_before_detection": stop + 0.032 < event["wall"],
    }


def interruption(events, boundary, sound):
    kinds = [item["type"] for item in events]
    rechecks = len(kinds) - 4
    if rechecks < 0 or kinds != ["endpoint"] + ["overlap_ignored"] * rechecks + [
        "barge_in",
        "endpoint",
        "endpoint",
    ]:
        raise ValueError("Expected one interruption after the first turn")
    if any(
        not math.isfinite(t["t"]) or not math.isfinite(t["wall"]) or t["wall"] < t["t"] - 0.032
        for t in events
    ) or any(a["t"] >= b["t"] or a["wall"] > b["wall"] for a, b in pairwise(events)):
        raise ValueError("Invalid event ordering")
    start = events[1]["t"]
    cut = after_cut(boundary, sound, events[-3])
    return cut | {
        "first_check_s": start,
        "from_first_check_s": max(0, cut["last_active_s"] - start),
        "rechecks": rechecks,
    }


def layout(mode, barge):
    if mode not in ("audio", "words", "off"):
        raise ValueError("Unexpected dialogue mode")
    prior = [0, 0, 0] if mode == "off" else [0, 0, 1] if barge else [0, 1, 2]
    return [(count, 8 * (1 + count if mode == "audio" else 1)) for count in prior]


def pair_cut(old, new):
    if old["fallback"] != "whisper" or new["fallback"] == "whisper" or len(old["turns"]) != 3:
        raise ValueError("Expected distinct interruption recognizers")
    for a, b in zip(old["turns"], new["turns"], strict=True):
        if any(a[k] != b[k] for k in ("heard", "start", "input_samples")):
            raise ValueError("Final speech recognition or source changed")
    previous = old["interruption"]
    candidate = new["interruption"]
    if candidate["first_check_s"] != previous["first_check_s"]:
        raise ValueError("First overlap check changed")
    return candidate["from_first_check_s"] - previous["from_first_check_s"]


def verify_pair(left, right):
    if left["origin"] != "stream" or right["origin"] != "replay" or len(left["turns"]) != 3:
        raise ValueError("Expected live and replay")
    for a, b in zip(left["turns"], right["turns"], strict=True):
        for key in SAME:
            if a[key] != b[key]:
                raise ValueError("Stream mismatch in " + key)


def assemble(barge):
    name = "barge" if barge else "spaced"
    path = ROOT / f"{name}.wav"
    buf = array.array("h")
    for scene, pause in zip(CLIPS, (0, 2.3 if barge else 13, 11), strict=True):
        buf.extend(array.array("h", [0]) * round(pause * 16000))
        buf.extend(pcm(Path(f"data/delivery/audio/1043_{scene}_XX.wav"), 16000))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f, wave.open(f, "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes(buf)
    if pcm(path, 16000) != buf:
        raise ValueError("Input mismatch")
    return {"name": name, "sample_count": len(buf), "sha": digest(path)}


def call(name, mode, encoder, replay=False, suffix=""):
    barge = name == "barge"
    origin = "replay" if replay else "stream"
    kind = "replay" if replay else "live"
    path = ROOT / f"{name}_{mode}_{encoder}_{kind}{suffix}"
    session = json.loads((path / "turns.json").read_bytes())
    report = json.loads((path / "model.json").read_bytes())
    events = session["events"]
    endpoints = [e for e in events if e["type"] == "endpoint"]
    turns = session["history"]
    if (
        report["memory"] != mode
        or report["asr"] != "stream"
        or report["latency"] != session["latency"]
        or report["latency"]["streaming_asr"] != {"ok": 3}
        or (not barge and [e["type"] for e in events] != ["endpoint"] * 3)
        or [t["role"] for t in turns] != ["user", "assistant"] * 3
        or any(t["cue_suffix"] for t in turns)
        or turns[1]["text"].endswith("—") != barge
    ):
        raise ValueError("Incorrect history or recognition")
    edges = split_samples(endpoints)
    chunks = segments(path / "turns.wav", edges)
    results = []
    aligned = zip(
        endpoints,
        report["requests"],
        session["streaming_turns"],
        session["endpoint_to_audio_s"],
        session["last_voice_to_audio_s"],
        chunks,
        layout(mode, barge),
        strict=True,
    )
    for i, (e, r, s, delay, last, sound, context) in enumerate(aligned):
        user, answer = turns[i * 2 : i * 2 + 2]
        if not (
            r["tick_source"] == origin
            and r["arm"] == encoder + ".all.32677.pooled"
            and r["backend"] == "mlx"
            and r["control"] == "hard"
            and r["status"] == "spoken_candidate"
            and r["limited"] is False
            and r["generated_count"] > 0
            and (r["history_exchanges"], r["audio_tokens"]) == context
            and r["input_samples"] == s["received"] == s["consumed"] > 0
            and r["input_samples"] % 1280 == r["ignored_tail_samples"]
            and s["status"] == "ok"
            and not s["error"]
            and user["text"] == e["heard"]
            and user["text"].strip()
            and answer["text"].strip()
            and 0 < delay <= last
            and math.isfinite(last)
            and abs(e["t"] + delay - (edges[i] + sound["leading"]) / RATE) <= 0.0325
        ):
            raise ValueError(f"Unverified turn {i} in {path.name}")
        results.append(
            {
                **{k: r[k] for k in SAME if k in r},
                "start": s["start_sample"],
                "heard": e["heard"],
                "answer": answer["text"],
                "pcm": sound["sha256"],
                "playback": sound,
                "first_audio_s": delay,
                "interrupted": i == 0 and barge,
            }
        )
    return {
        "origin": origin,
        "memory": mode,
        "turns": results,
        "interruption": interruption(events, edges[1], chunks[0]) if barge else None,
        "fallback": report.get("fallback", "whisper"),
        "capture_cli_sha256": digest(Path("scripts/v6_dialogue_call.py"))
        if "fallback" in report
        else "646f671867d82f3052dcc1d0ccefcdc34ec10e40ed2b75e7a0cd6b31bc9af99b",
        "repeat": len({r["answer"] for r in results}) < len(results),
        "inputs": {
            str(p): digest(p)
            for p in (path / "model.json", path / "turns.json", path / "turns.wav")
        },
    }


def check():
    inputs = [assemble(barge) for barge in (False, True)]
    contexts = {}
    for encoder in ("continued", "wide"):
        live = call("spaced", "audio", encoder, suffix="_cut")
        replay = call("spaced", "audio", encoder, True)
        verify_pair(live, replay)
        contexts[encoder] = {"live": live, "replay": replay}
    interruptions = call("barge", "audio", "continued", suffix="_cut")
    fallback = {}
    for mode in ("bounded", "single", "moonshine"):
        other = call("barge", "audio", "continued", suffix="_" + mode)
        if other["fallback"] != mode:
            raise ValueError("Recognizer does not match its trace")
        fallback[mode] = {
            "seconds_vs_first_check_delta": pair_cut(interruptions, other),
            "capture": other,
        }
    text_history = call("spaced", "words", "continued")
    no_history = call("spaced", "off", "continued", suffix="_cut")
    main = contexts["continued"]["live"]
    for other in (text_history, no_history, contexts["wide"]["live"]):
        for a, b in zip(main["turns"], other["turns"], strict=True):
            if any(a[k] != b[k] for k in ("start", "heard", "input_samples")):
                raise ValueError("Source mismatch across modes")
    for other in (text_history, no_history, interruptions):
        if any(
            main["turns"][0][k] != other["turns"][0][k] for k in SAME if k not in ("pcm", "answer")
        ):
            raise ValueError("Unequal first turn")
    source = [
        Path(p)
        for p in (
            "scripts/v6_dialogue_call.py",
            "scripts/v6_dialogue_asr.py",
            "src/inkling_duplex/spoken_history.py",
            "scripts/v6_dialogue_smoke.py",
        )
    ]
    return {
        "study": "wiring_only_concatenated_unrelated_readings",
        "audio_rate": RATE,
        "boundary": "split_at_later_of_endpoint_and_processing_clock_trim_only_boundary_zeros",
        "verification_sources": {str(p): digest(p) for p in source},
        "inputs": inputs,
        "contexts": contexts,
        "interrupted": interruptions,
        "fallback_checks": fallback,
        "words": text_history,
        "off": no_history,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("assemble", "compare", "verify"))
    args = cli.parse_args()
    if args.action == "assemble":
        print([assemble(v) for v in (False, True)])
    else:
        result = check()
        if args.action == "compare":
            from scripts.v6_nv_hold import write_once

            write_once(RECORD, result)
        elif result != json.loads(RECORD.read_bytes()):
            raise ValueError("Dialogue evidence changed")
        print({k: v["live"]["repeat"] for k, v in result["contexts"].items()})
