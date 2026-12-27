import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from scripts.v6_pause_pairs import tally

BASE = Path("out/encoder_v6")


def read(path):
    return json.loads(path.read_bytes())


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forwarded(suffix, prompt):
    _, sep, body = prompt.rpartition("<|message_user|><|content_text|>")
    text, end, _ = body.partition("<|end_message|>")
    return bool(suffix and sep and end and text.strip() == suffix.strip())


def tagged(text):
    _, sep, tags = text.rpartition('"')
    return bool(sep and re.search(r"\bheard=filled_pause@(?:w\d+|\d+ms)\b", tags))


def matched_latency(runs):
    if not runs:
        raise ValueError("Require live comparisons")
    files = set(next(iter(runs.values())))
    if (
        not files
        or any(set(measured) != files for measured in runs.values())
        or any(
            v is not None and (not math.isfinite(v) or v < 0)
            for measured in runs.values()
            for v in measured.values()
        )
    ):
        raise ValueError("Unmatched IDs or invalid live latency")
    matched = [i for i in sorted(files) if all(v[i] is not None for v in runs.values())]
    return {
        "files": len(files),
        "complete": len(matched),
        "medians": {
            k: statistics.median(row[i] for i in matched) if matched else None
            for k, row in runs.items()
        },
    }


def row_evidence(run, summary, trace):
    users = [t for t in summary["history"] if t["role"] == "user"]
    suffixes = [t["cue_suffix"] for t in users]
    endpoints = [
        e for e in summary["events"] if e["type"] == "endpoint" and e.get("heard")
    ]
    prompts = [s["prompt"] for s in trace["streams"]]
    tts = trace["synthesis_calls"]
    if (
        suffixes != run["cue_suffixes"]
        or len(prompts) != run["prompts"]
        or len(users) != run["users"]
        or sum(c.get("style") is not None for c in tts) != run["styles"]
    ):
        raise ValueError("Different run details in playback and traces")
    consumed = [s for s in suffixes if any(forwarded(s, prompt) for prompt in prompts)]
    if len(set(suffixes)) != len(suffixes):
        raise ValueError("Cannot identify repeated cues without a turn ID")
    leak = re.compile(
        r"<\||\b(?:hesitation|urgency|tone|evidence|heard|emphasis)\s*=", re.IGNORECASE
    )
    times = [
        round(e["audio_start_sample"] * 1000 / 16000)
        + (a["start_ms"] + a["end_ms"]) // 2
        for e in endpoints
        for a in e.get("acoustic_units", {}).get("alerts", [])
        if a["event"] == "filled_pause"
    ]
    if times != run["delivered_ms"]:
        raise ValueError("Filler alerts disagree with PCM offsets")
    return {
        "events_to_prompt": sum(map(tagged, consumed)),
        "events_to_history": sum(map(tagged, suffixes)),
        "focus_to_prompt": sum(" emphasis=w" in s.rsplit('"', 1)[-1] for s in consumed),
        "all_cues_forwarded": len(consumed),
        "endpoint_turns": len(endpoints),
        "direct_policy": sum(
            e.get("decision", {}).get("source") == "policy" for e in endpoints
        ),
        "direct_reasoning": sum(
            e.get("decision", {}).get("source") == "reasoning" for e in endpoints
        ),
        "cue_history": sum(bool(s) for s in suffixes),
        "multi": int(len(endpoints) > 1),
        "with_speed_change": int(
            any(c["style"] and abs(c["style"]["speed"] - 1) > 0.001 for c in tts)
        ),
        "calls": len(tts),
        "leaks": sum(bool(leak.search(c["text"])) for c in tts),
        "barge_ins": sum(e["type"] == "barge_in" for e in summary["events"]),
    }


def compare(path, arms, size):
    runs = read(path / "replay.json")
    if len(runs) != size * len(arms) or {r["arm"] for r in runs} != set(arms):
        raise ValueError("Incomplete playback panel")
    latency = {}
    rows = {}
    model = set()
    digests = {"replay": signature(path / "replay.json")}
    for arm in arms:
        records = [r for r in runs if r["arm"] == arm]
        details = []
        if len(records) != size or len({x["id"] for x in records}) != size:
            raise ValueError("Repeated or missing inputs")
        for index, run in enumerate(records):
            data = path / f"{arm}_{index}.json"
            trace_path = data.with_suffix(".trace.json")
            for source in (data, trace_path, data.with_suffix(".wav")):
                digests[source.name] = signature(source)
            trace = read(trace_path)
            model.add(trace["model_id"])
            info = row_evidence(run, read(data), trace)
            details.append(info)
        totals = {k: sum(d[k] for d in details) for k in details[0]}
        totals.update(
            {
                k: sum(r[k] for r in records)
                for k in (
                    "valid",
                    "prompts",
                    "word_scores",
                    "alerts",
                    "token_pairs",
                    "scored_pairs",
                    "word_aligned_pairs",
                    "styles",
                    "affect_calls",
                    "affect_ms_total",
                )
            }
        )
        latency[arm] = {
            r["id"]: r["earliest_pcm_after_last_voice_s"] if r["valid"] else None
            for r in records
        }
        rows[arm] = totals
    if len(model) != 1:
        raise ValueError("Different language models")
    out = {
        "model": model.pop(),
        "latency": matched_latency(latency),
        "arms": rows,
        "files": digests,
    }
    return out


def pcm_identity(record):
    from soundfile import SoundFile

    path = Path(record["path"])
    if signature(path) != record["sha256"]:
        raise ValueError("Recording changed since replay")
    with SoundFile(path) as audio:
        if (
            audio.samplerate != 16000
            or audio.channels != 1
            or audio.subtype != "FLOAT"
            or audio.frames != record["end_sample"] - record["start_sample"]
        ):
            raise ValueError("Changed PCM clock")
        pcm = hashlib.sha256(
            audio.buffer_read(audio.frames, dtype="float32")
        ).hexdigest()
    return {k: v for k, v in record.items() if k not in {"sha256", "path"}} | {
        "pcm": pcm
    }


def pauses(root):
    panel = root / "inputs/panel.json"
    clips = read(panel)
    ref = read(BASE / "paired_wires/inputs/panel.json")

    frozen = [pcm_identity(c) for c in ref]
    if frozen != [pcm_identity(c) for c in clips]:
        raise ValueError("Changed pause replay inputs")
    study = compare(root, ("v5", "recent-events", "bundle"), 10)
    study["files"][panel.name] = signature(panel)
    study["pcm"] = [row["pcm"] for row in frozen]
    outcome = read(root / "delivery.json")
    runs = read(root / "replay.json")
    for arm, m in study["arms"].items():
        records = [r for r in runs if r["arm"] == arm]
        counts = tally(clips, records)
        if [c["id"] for c in clips] != [r["id"] for r in records] or counts != outcome[
            arm
        ]:
            raise ValueError("Unmatched pause selection or evidence")
        m["detection"] = counts
    study["trimmed_clips"] = sum(c["trimmed"] for c in clips)
    return study


def ranking(root):
    return compare(root, ("v5", "v6", "recent-events", "bundle"), 4)


if __name__ == "__main__":
    results = {
        "ranking": ranking(BASE / "rank_wall"),
        "pauses": pauses(BASE / "pause_wall"),
    }
    if len({s["model"] for s in results.values()}) != 1:
        raise ValueError("Different baseline models")
    for study in results.values():
        print(study["latency"])
        for arm, metrics in study["arms"].items():
            print(arm, metrics)
    results["code"] = {
        path.name: signature(path)
        for path in (
            Path(__file__),
            Path("scripts/v6_live.py"),
            Path("scripts/v6_pause_pairs.py"),
        )
    }
    (BASE / "live_wiring.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
