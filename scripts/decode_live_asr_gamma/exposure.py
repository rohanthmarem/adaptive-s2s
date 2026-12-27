from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import decode_live_asr_panel as panel
from spoken_reasoning import digest

from . import sources

BUNDLE = Path("out/encoder_v6/gamma232")
GRAPH = BUNDLE / "ticks.onnx"
READOUT = BUNDLE / "readout.pt"
HEAD = sources.PRIOR.parent / "fit_gamma232/ami.npz"
EVIDENCE = Path("experiments/encoder_v6")
ALIGN = EVIDENCE / "gamma232_alignment.json"
TRACE = EVIDENCE / "trace_gamma232.json"
RECIPE = EVIDENCE / "alignment_protocol.json"
PROJECTION = BUNDLE.with_name("gamma232_units") / "projection.json"
DIR = sources.TARGET.parent
OUT = DIR / "exposure.json"
RATE = panel.SR
WINDOW = 64 * 1280


def union(intervals):
    result = []
    for a, b in sorted(intervals):
        if not 0 <= a < b:
            raise ValueError("Expected nonempty source intervals")
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def same_audio(files, name):
    asset = files[name]
    return asset["pcm"], asset["channels"], asset["frames"]


def by_source(files, rows):
    groups = defaultdict(list)
    for row in rows:
        key = same_audio(files, row["meeting"])
        if row["stop"] > key[2]:
            raise ValueError("Clip not contained in its recording")
        groups[key].append((row["start"], row["stop"]))
    return {k: union(v) for k, v in groups.items()}


def intersect(a, b, other):
    return sum(max(0, min(b, y) - max(a, x)) for x, y in other)


def coverage(files, clips, known):
    intervals = by_source(files, known)
    seen_speakers = {s for r in known for s in r["speakers"]}
    seen_meetings = {r["meeting"] for r in known}
    matching = [r for r in clips if same_audio(files, r["meeting"]) in intervals]
    used = [
        r for r in matching if intersect(r["start"], r["stop"], intervals[same_audio(files, r["meeting"])])
    ]
    common = sum(
        intersect(a, b, intervals.get(src, ()))
        for src, spans in by_source(files, clips).items()
        for a, b in spans
    )
    return {
        "shared_actors": len({r["speaker"] for r in clips} & seen_speakers),
        "shared_meeting_ids": len({r["meeting"] for r in clips} & seen_meetings),
        "same_recording_meetings": len({r["meeting"] for r in matching}),
        "same_recording_clips": len(matching),
        "overlapping_clips": len(used),
        "overlapping_meetings": len({r["meeting"] for r in used}),
        "overlapping_actors": len({r["speaker"] for r in used}),
        "overlapping_samples": common,
        "overlapping_seconds": common / RATE,
    }


def head_windows(records, manifest):
    result = {"train": [], "validation": []}
    keys = {}
    watch = defaultdict(dict)
    pad = panel.read(RECIPE)["training"]["pad_seconds"]
    for row in records:
        if row["kind"] != "ami":
            continue
        key, idx = row["id"].rsplit("-", 1)
        if key != row["meeting"] or int(idx) in watch[key]:
            raise ValueError("Wrong source index")
        watch[key][int(idx)] = row
    for key, subset in sorted(watch.items()):
        path = panel.SCENARIO / "turns" / (key + ".jsonl")
        keys[str(path)] = digest(path)
        meeting = manifest[key]
        with path.open() as stream:
            for i, line in enumerate(stream):
                if i not in subset:
                    continue
                row = subset.pop(i)
                turn = json.loads(line)
                if (
                    meeting["speakers"][turn["speaker"]] != turn["global_speaker"]
                    or row["split"] != meeting["split"]
                    or row["split"] != turn["split"]
                    or row["team"] != turn["team"]
                    or row["start"] != max(0, round((turn["start"] - pad) * RATE))
                    or row["stop"]
                    != min(round(meeting["duration_s"] * RATE), round((turn["end"] + pad) * RATE))
                ):
                    raise ValueError("Alignment clip no longer matches its original recording")
                result[row["split"]].append(
                    {
                        "meeting": key,
                        "start": row["start"],
                        "stop": row["stop"],
                        "speakers": [turn["global_speaker"]],
                    }
                )
        if subset:
            raise ValueError("Missing alignment training or selection data")
    return result, panel.signature(keys)


def pretraining(files, manifest):
    index = panel.read(sources.INDEX)
    if (
        digest(sources.INDEX) != panel.read(PROJECTION)["source"]
        or digest(sources.INDEX) != panel.read(EVIDENCE / "extended_protocol.json")["index_sha"]
    ):
        raise ValueError("Wrong gamma232 index")
    records = index["records"]
    hashes = {v["sha256"]: v for v in records.values()}
    if len(hashes) != len(records):
        raise ValueError("Duplicate source file")
    known = []
    for name, src in files.items():
        if src["sha256"] not in hashes:
            continue
        v = hashes[src["sha256"]]
        end = round(v["seconds"] * RATE)
        if end != src["frames"] // WINDOW * WINDOW:
            raise ValueError("Incomplete encoder source windows")
        known.append(
            {"meeting": name, "start": 0, "stop": end, "speakers": list(manifest[name]["speakers"].values())}
        )
    if len(known) != sum(v["source"] == "ami_scenario" for v in records.values()):
        raise ValueError("Lost gamma232 source")
    return known


def cohort(files, clips, tracks):
    n = sum(r["stop"] - r["start"] for r in clips)
    if n != sum(b - a for spans in by_source(files, clips).values() for a, b in spans):
        raise ValueError("Repeated study waveform")
    return {
        "actors": len({r["speaker"] for r in clips}),
        "meetings": len({r["meeting"] for r in clips}),
        "teams": len({r["team"] for r in clips}),
        "clips": len(clips),
        "samples": n,
        "seconds": n / RATE,
        "exposure": {k: coverage(files, clips, v) for k, v in tracks.items()},
    }


def inventory():
    files = panel.read(sources.TARGET)
    prior = panel.read(sources.PRIOR)["rows"]
    manifest = {r["meeting"]: r for r in panel.read(panel.MEETINGS)}
    if any(r["sha"] in {f["sha256"] for f in files.values()} for r in prior if r["kind"] == "expresso"):
        raise ValueError("Unresolved cross-corpus source")
    head, turn_hash = head_windows(prior, manifest)
    front = pretraining(files, manifest)
    training, validation = head["train"], head["validation"]
    settings = panel.read(ALIGN)
    if (
        settings["selected"] != "ami"
        or settings["identity"]["selection"] != digest(sources.PRIOR)
        or settings["systems"]["ami"]["sha"] != digest(HEAD)
        or settings["identity"]["graph"] != digest(GRAPH)
        or panel.read(TRACE)["readout"] != digest(READOUT)
        or settings["systems"]["ami"]["training_clips"] != len(training)
    ):
        raise ValueError("Changed gamma clock")
    tracks = {
        "gamma20_fit": training,
        "gamma20_selection": validation,
        "gamma232_ssl": front,
        "any": training + validation + front,
    }
    arms = {k: panel.panel(k) for k in panel.SETS}
    for name, clips in arms.items():
        if panel.signature(clips) != panel.read(panel.DATA)["panels"][name]["selection"]:
            raise ValueError("Changed ASR source panel")
    arms["all"] = [clip for clips in arms.values() for clip in clips]
    refs = [
        panel.MEETINGS,
        sources.PRIOR,
        sources.TARGET,
        sources.INDEX,
        PROJECTION,
        ALIGN,
        GRAPH,
        HEAD,
        READOUT,
        TRACE,
        RECIPE,
        EVIDENCE / "extended_protocol.json",
        Path("scripts/v6_ssl_cache.py"),
        Path("scripts/v6_alignment_data.py"),
        Path("scripts/v6_alignment_fit.py"),
        panel.DATA,
    ]
    return {
        "paths": {str(p): digest(p) for p in refs},
        "turn_sources": turn_hash,
        "recordings": len(files),
        "unique_pcm": len({same_audio(files, k) for k in files}),
        "source_bytes": sum(v["frames"] * v["channels"] * 2 for v in files.values()),
        "pretraining_ami_scenario_files": len(front),
        "pretraining_ami_scenario_windows": sum(v["stop"] // WINDOW for v in front),
        "head_fit_windows": len(training),
        "head_selection_windows": len(validation),
        "unselected_expresso_windows": sum(v["kind"] == "expresso" for v in prior),
        "panels": {
            name: {
                scope: cohort(
                    files,
                    [r for r in clips if scope == "all" or (r["kind"] == "brief") == (scope == "brief")],
                    tracks,
                )
                for scope in ("all", "main", "brief")
            }
            for name, clips in arms.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "check"))
    result = inventory()
    if p.parse_args().action == "freeze":
        panel.freeze(OUT, result)
    elif panel.read(OUT) != result:
        raise ValueError("Changed gamma exposure")
    for name, scopes in result["panels"].items():
        print(name, scopes["all"])
