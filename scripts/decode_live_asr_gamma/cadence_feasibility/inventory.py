from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from .eligibility import RATE, census, describe, digest

GAMMA = Path("experiments/decode/live_asr/gamma")
PRIMARY = GAMMA / "cadence"
SECONDARY = GAMMA / "cadence_secondary"
ROOT = GAMMA / "cadence_feasibility"
PRIVATE = Path("out/decode/live_asr/gamma/cadence_feasibility")
POLICY = ROOT / "census_policy.json"
MANIFEST = Path("data/conversation/manifest.json")
SCENARIO = MANIFEST.parent / "ami_scenario/manifest.json"
MANUAL = MANIFEST.parent / "ami_public_manual_1.6.2.zip"
MIXES = Path("scripts/ami_headsets.json")
ICSI = MANIFEST.parent / "icsi/ICSI_plus_NXT.zip"
ICSI_MIXES = Path("experiments/encoder_v6/icsi_involvement_protocol.json")
ICSI_HELD = Path("scripts/icsi_headsets.json")
SPLITS = Path("out/reasoning/note/meetings.zip")
CACHE = [Path("out/conversation") / d for d in ("full", "longform", "verbatim")]


class Inputs:
    def __init__(self):
        self.fingerprints = {}

    def check(self, path, expected=None):
        with path.open("rb") as stream:
            value = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected is not None and expected != value:
            raise ValueError("Unexpected input identity: " + str(path))
        self.fingerprints[str(path)] = value

    def read(self, path, expected=None):
        self.check(path, expected)
        return json.loads(path.read_bytes())


class ArchivedWords:
    def __init__(self, bank, meeting):
        self.bank = bank
        self.allowed = {f"words/{meeting['meeting']}.{c}.words.xml" for c in meeting["speakers"]}

    def read(self, name):
        if name not in self.allowed:
            raise ValueError("Unselected annotation member")
        self.allowed.remove(name)
        return self.bank.read(name)


def cache_inventory(records):
    names = set()
    files = {}
    for directory in CACHE:
        entries = sorted(os.listdir(directory))
        files[str(directory)] = {"entries": len(entries), "sha256": digest(entries)}
        names.update(key for key in records if any(key.casefold() in name.casefold() for name in entries))
    return names, files


def timed_tracks(inputs, scenario, fingerprints, evidence, allow):
    from .. import exposure, sources

    registered = evidence["paths"]
    alignment = inputs.read(sources.PRIOR, registered[str(sources.PRIOR)])["rows"]
    inputs.check(exposure.RECIPE, registered[str(exposure.RECIPE)])
    for r in alignment:
        if r["kind"] == "ami":
            if r["meeting"] not in scenario or r["split"] not in ("train", "validation"):
                raise ValueError("Unknown timing source")
            allow(SCENARIO.parent / "turns" / (r["meeting"] + ".jsonl"))
    tracks, signature = exposure.head_windows(alignment, scenario)
    if signature != evidence["turn_sources"]:
        raise ValueError("Changed gamma timing sources")
    return {
        "gamma_timing_" + split: [
            (fingerprints[r["meeting"]]["sha256"], r["start"], r["stop"], r["speakers"]) for r in records
        ]
        for split, records in tracks.items()
    }


def overlap(rows, intervals):
    from ..exposure import intersect, union

    clips, windows = defaultdict(list), defaultdict(list)
    actors = set()
    for file_id, start, stop, people in intervals:
        windows[file_id].append((start, stop))
        actors.update(digest(["ami", person]) for person in people)
    windows = {k: union(v) for k, v in windows.items()}
    for r in rows:
        clips[r["recording"]].append((r["start"], r["stop"]))
    common = sum(
        intersect(a, b, windows.get(src, ())) for src, cuts in clips.items() for a, b in union(cuts)
    )
    return {
        "shared_speakers": len({r["actor"] for r in rows} & actors),
        "shared_recordings": len(set(clips) & set(windows)),
        "overlapping_windows": sum(
            intersect(r["start"], r["stop"], windows.get(r["recording"], ())) > 0 for r in rows
        ),
        "overlapping_s": common / RATE,
    }


def history(inputs, manifest, locked, allow):
    from .. import exposure, sources

    scenario = {r["meeting"]: r for r in inputs.read(SCENARIO, locked[str(SCENARIO)])}
    files = inputs.read(sources.TARGET, locked[str(sources.TARGET)])
    live = GAMMA.parent / "inputs.json"
    earlier = inputs.read(live, locked[str(live)])["panels"]
    evidence = inputs.read(exposure.OUT, locked[str(exposure.OUT)])
    index = inputs.read(sources.INDEX, evidence["paths"][str(sources.INDEX)])["records"]
    previous = [
        (files[r["meeting"]]["sha256"], r["start"], r["stop"], scenario[r["meeting"]]["speakers"].values())
        for stage in earlier.values() for r in stage["rows"]
    ]
    seen, cache = cache_inventory(manifest)
    other_notes = {k for k, r in scenario.items() if r["split"] != "train" or k == "ES2003a"}
    old_actors = {person for _, _, _, actors in previous for person in actors}
    old_actors.update(actor for k in other_notes for actor in scenario[k]["speakers"].values())
    old_actors.update(actor for k in seen for actor in manifest[k]["speakers"].values())
    earlier_hashes = {v["sha256"] for v in files.values()} | {manifest[k]["audio_sha256"] for k in seen}
    earlier_names = set(scenario) | seen
    earlier_spans = [
        (manifest[k]["audio_sha256"], 0, manifest[k]["samples"], manifest[k]["speakers"].values())
        for k in seen
    ] + [
        (files[k]["sha256"], 0, files[k]["frames"], scenario[k]["speakers"].values())
        for k in other_notes & set(files)
    ]
    tracks = timed_tracks(inputs, scenario, files, evidence, allow)
    tracks["prior_asr"] = previous + earlier_spans
    ssl = {v["sha256"]: v for v in index.values()}
    if len(ssl) != len(index):
        raise ValueError("Ambiguous pretraining sources")
    front = []
    for r in manifest.values():
        if r["audio_sha256"] in ssl:
            end = round(ssl[r["audio_sha256"]]["seconds"] * RATE)
            if end != r["samples"] // exposure.WINDOW * exposure.WINDOW:
                raise ValueError("Changed pretraining range")
            front.append((r["audio_sha256"], 0, end, r["speakers"].values()))
    for name, r in files.items():
        if r["sha256"] in ssl:
            end = round(ssl[r["sha256"]]["seconds"] * RATE)
            front.append((r["sha256"], 0, end, scenario[name]["speakers"].values()))
    tracks["gamma_ssl"] = front
    facts = {
        "known_scenario_meetings": len(scenario), "scenario_file_fingerprints": len(files),
        "live_asr_clips": len(previous), "legacy_cache_meetings": len(seen), "legacy_filenames": cache,
        "legacy_train_meetings": sum(manifest[k]["split"] == "train" for k in seen),
        "other_note_meetings_conservatively_excluded": len(other_notes),
        "other_note_fingerprints_available": len(other_notes & set(files)),
        "gamma_turn_metadata_sha256": evidence["turn_sources"],
    }
    return earlier_names, earlier_hashes, old_actors, tracks, facts


def ami(inputs, policy, allow, checkpoint):
    frozen = SECONDARY / "registration.json"
    previous = SECONDARY / "prepare.failure.json"
    locked = inputs.read(frozen, policy["registration_sha256"])["files"]
    baseline = inputs.read(previous, policy["failure_sha256"])["eligible"]
    for rel in (
        "scripts/decode_live_asr_panel.py", "scripts/decode_live_asr_gamma/cadence/cohort.py",
        "scripts/decode_live_asr_gamma/cadence/plan.py",
        "scripts/decode_live_asr_gamma/cadence/schedule.py", "scripts/decode_live_asr_gamma/exposure.py",
        "scripts/decode_live_asr_gamma/sources.py", str(PRIMARY / "proposal.json"),
    ):
        inputs.check(Path(rel), locked[rel])
    from decode_live_asr_panel import events

    from ..cadence import cohort

    if policy["ami"]["annotation_sha256"] != cohort.MANUAL_SHA:
        raise ValueError("Conflicting source pins")
    inputs.check(MANUAL, cohort.MANUAL_SHA)
    raw = inputs.read(MANIFEST, locked[str(MANIFEST)])
    manifest = {r["meeting"]: r for r in raw}
    if len(raw) != len(manifest):
        raise ValueError("Duplicate manifest keys")
    expected = inputs.read(MIXES)
    train = {k: r for k, r in manifest.items() if r["split"] == "train"}
    others = {s for r in raw if r["split"] != "train" for s in r["speakers"].values()}
    if any(
        not name.startswith(("EN", "IN")) or expected[name] != r["audio_sha256"]
        or others.intersection(r["speakers"].values()) for name, r in train.items()
    ):
        raise ValueError("Invalid AMI split or recording identity")
    blocked, hashes, actors, tracks, audit = history(inputs, manifest, locked, allow)
    raw_counts = {"EN": Counter(), "IN": Counter()}
    rejected = Counter()
    pool = []
    with ZipFile(MANUAL) as archive:
        for name, r in sorted(train.items()):
            checkpoint()
            reader = ArchivedWords(archive, r)
            stream = events(reader, r)
            if not stream:
                rejected["empty_or_invalid_event_streams"] += 1
            cuts = list(cohort.candidates(stream, r))
            raw_counts[name[:2]].update(c["kind"] for c in cuts)
            if name in blocked or r["audio_sha256"] in hashes:
                rejected["meeting_or_file_alias_windows"] += len(cuts)
                continue
            fresh = [c for c in cuts if c["speaker"] not in actors]
            rejected["prior_asr_actor_windows"] += len(cuts) - len(fresh)
            pool.extend(describe(fresh, stream, r["audio_sha256"], name[:2], "ami"))
    if raw_counts != baseline:
        raise ValueError("Metadata extraction differs from retained candidate counts")
    results, witnesses = census(pool, policy["target_per_length"])
    exposure = {
        tag: {key: overlap(rows, spans) for key, spans in tracks.items()}
        for tag, rows in ({"candidates": pool} | witnesses).items() if rows is not None
    }
    if any(any(fact["prior_asr"].values()) for fact in exposure.values()):
        raise ValueError("Earlier measurements still present")
    return {
        "meetings_train": len(train), "unfiltered_annotation_counts": raw_counts, "excluded": dict(rejected),
        "train_file_aliases": len(train) - len({r["audio_sha256"] for r in train.values()}),
        "audit": audit, "coverage": exposure, "capacity": results,
    }, pool, witnesses, hashes | {r["audio_sha256"] for r in raw}
