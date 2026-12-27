from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate
from pathlib import Path
from zipfile import ZipFile

from reasoning_floor_context import HISTORY, observe
from reasoning_floor_data import (
    ARCHIVE,
    BASE,
    CLOCK,
    EXPERIMENT,
    FEEDBACK,
    INVENTORY,
    PINS,
    ROOT,
    SCENES,
    VOCAB,
    candidates,
    digest,
    frame_offset,
    line,
    save,
    sha,
    words,
)
from reasoning_floor_labels import Label, labels

DIRECTORY = Path(__file__).resolve().parent
INDEX = EXPERIMENT / "reasoning_floor_time_inventory.json"
SPEC = EXPERIMENT / "reasoning_floor_time_protocol.json"
LOCK = EXPERIMENT / "reasoning_floor_time_lock.json"
RESULT = EXPERIMENT / "reasoning_floor_time_results.json"
PARTS = ("fit", "calibrate", "scenario", "natural")
PRIOR = {
    INVENTORY: "355d638226b39ce3f40b0ebea29f427f255aec3db037add3d3e4706b5a7e3ca4",
    EXPERIMENT
    / "reasoning_floor_lock.json": "2b2847971970050b6fb8ee8e1e9b2fa078d3613ca9ebc207c98b4abc640ccafc",
    EXPERIMENT
    / "reasoning_floor_results.json": "613969a43d4a35ab5628111b92df1428256ecee10938ab7b831a86c93edc40a0",
}
SOURCES = {
    path: PINS[path]
    for path in (ARCHIVE, BASE / "manifest.json", SCENES / "manifest.json")
} | PRIOR
HORIZON = 160_000
FOLLOW = 1_200_000
STEP = 20_000
BINS = HORIZON // STEP


def source_files():
    return [
        *sorted(DIRECTORY.glob("reasoning_floor_time_*.py")),
        *(
            DIRECTORY.parent / ("reasoning_floor_" + name + ".py")
            for name in ("guard", "data", "labels", "context", "model")
        ),
        DIRECTORY.parent / "guard_spoken_reasoning.py",
        DIRECTORY.parent / "synthesis_focus_guard.py",
    ]


def hashes(paths):
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def participants(rows):
    return {person for row in rows for person in row["speakers"].values()}


def clusters(rows):
    parents = {person: person for person in participants(rows)}

    def root(person):
        while parents[person] != person:
            person = parents[person]
        return person

    for row in rows:
        members = sorted({root(name) for name in row["speakers"].values()})
        for person in members[1:]:
            parents[person] = members[0]
    groups = sorted({root(speaker) for speaker in parents})
    return {
        row["meeting"]: "natural_"
        + str(groups.index(root(next(iter(row["speakers"].values())))) + 1)
        for row in rows
    }


def split():
    for path, pin in SOURCES.items():
        if digest(path) != pin:
            raise ValueError("Changed source " + path.name)
    prior = json.loads(INVENTORY.read_text())["teams"]
    allowed = set(prior["fit"] + prior["calibration"])
    if allowed & set(prior["evaluation"]) or len(allowed) != 23:
        raise ValueError("Original held teams must be excluded")
    scenario = [
        r
        for r in json.loads((SCENES / "manifest.json").read_text())
        if r["split"] == "train" and r["team"] in allowed
    ]
    natural = [
        r
        for r in json.loads((BASE / "manifest.json").read_text())
        if r["split"] == "train"
    ]
    shared = participants(natural) & participants(scenario)
    cross = {r["team"] for r in scenario if shared & set(r["speakers"].values())}
    by_site = defaultdict(set)
    for row in scenario:
        if row["team"] not in cross:
            by_site[row["meeting"][:2]].add(row["team"])
    assignment = dict.fromkeys(cross, "scenario")
    for site, n_test, n_cal in (("ES", 3, 2), ("TS", 2, 1), ("IS", 1, 0)):
        ordered = sorted(by_site[site], key=lambda key: sha("floor-time-1/" + key))
        for i, team in enumerate(ordered):
            if team in assignment:
                raise ValueError("A participant group spans multiple sites")
            assignment[team] = (
                "scenario"
                if i < n_test
                else "calibrate"
                if i < n_test + n_cal
                else "fit"
            )
    if set(assignment) != allowed or Counter(assignment.values()) != {
        "fit": 9,
        "calibrate": 3,
        "scenario": 11,
    }:
        raise ValueError("Unrecognised policy partitions")
    sets = {name: [] for name in PARTS}
    for r in scenario:
        part = assignment[r["team"]]
        sets[part].append(r | {"part": part, "shared": r["team"] in cross})
    groups = clusters(natural)
    sets["natural"] = [
        r | {"part": "natural", "team": groups[r["meeting"]], "shared": False}
        for r in natural
    ]
    for part, rows in sets.items():
        rows.sort(key=lambda r: r["meeting"])
        if part in ("fit", "calibrate") and any(
            participants(rows) & participants(other)
            for key, other in sets.items()
            if key != part
        ):
            raise ValueError("A held speaker occurs in fitting or calibration")
    return sets


def frames(row):
    base = BASE if row["part"] == "natural" else SCENES
    return base / "causal" / (row["meeting"] + ".npy")


def anchors(items, row, stats):
    for i, word in candidates(items, row["samples"], stats):
        if (word.end + FOLLOW) * 16000 > row["samples"] * CLOCK:
            stats["censored"] += 1
            continue
        stats["included"] += 1
        stats["included_feedback"] += int(word.text in FEEDBACK)
        yield i, word


def inventory():
    sets = split()
    info = {}
    for part, rows in sets.items():
        info[part] = {
            "recordings": len(rows),
            "people": len(participants(rows)),
            "groups": sorted({r["team"] for r in rows}),
            "recording_order_sha256": sha(line([r["meeting"] for r in rows])),
        }
    fit = Counter()
    sequence = sha256()
    with ZipFile(ARCHIVE) as archive:
        for part, rows in sets.items():
            for row in rows:
                path = frames(row)
                with path.open("rb") as data:
                    offset = frame_offset(data, row["ticks"])
                if offset + 4 * row["ticks"] * 84 != path.stat().st_size:
                    raise ValueError("Incomplete causal input")
                if part == "natural":
                    prefix = "dialogueActs/" + row["meeting"] + ".adjacency-pairs.xml"
                    if prefix in archive.NameToInfo:
                        raise ValueError("Natural meeting annotation inventory changed")
                if part != "fit":
                    continue
                items = words(archive, row, Counter())
                for _, word in anchors(items, row, fit):
                    sequence.update(word.opaque.encode())
    result = {
        "partitions": info,
        "fitting_only": dict(fit),
        "fit_anchor_sha256": sequence.hexdigest(),
        "overlap_scenario_natural_speakers": len(
            participants(sets["scenario"]) & participants(sets["natural"])
        ),
        "cross_groups": sorted({r["team"] for r in sets["scenario"] if r["shared"]}),
        "old_seven_groups_included": 0,
        "non_training_recordings": 0,
        "inputs": hashes(SOURCES),
    }
    save(INDEX, result)
    print(json.dumps(result))


def reference(items, i):
    target = items[i]
    for j in range(i + 1, len(items)):
        other = items[j]
        delta = other.start - target.end
        if delta >= FOLLOW:
            break
        if (
            delta >= HORIZON
            and other.speaker == target.speaker
            and other.text
            and other.text not in VOCAB
        ):
            return 1
    return 0


def activity(items, i):
    target = items[i]
    for j in range(i + 1, len(items)):
        other = items[j]
        delta = other.start - target.end
        if delta >= HORIZON:
            break
        if delta >= 0 and other.speaker == target.speaker:
            return delta // STEP
    return BINS


def gold(archive, row, *, released=False):
    if (
        row["split"] != "train"
        or row["part"] not in PARTS
        or (row["part"] not in ("fit", "calibrate") and not released)
    ):
        raise ValueError("Cannot open outcomes before the prediction freeze")
    return None if row["part"] == "natural" else labels(archive, row, released=True)


def answer(mapping, items, i):
    event = (
        Label(-1, "", False)
        if mapping is None
        else mapping.get(items[i].key, Label(0, "", False))
    )
    return (-1 if mapping is None else event.role, reference(items, i), event.question)


class History:
    def __init__(self, items):
        self.items = items
        self.starts = [e.start for e in items]
        self.latest = list(accumulate((e.end for e in items), max))

    def at(self, word):
        left = bisect_right(self.latest, word.start - HISTORY)
        right = bisect_left(self.starts, word.end)
        seen = self.items[left:right]
        return observe(word, seen), seen
