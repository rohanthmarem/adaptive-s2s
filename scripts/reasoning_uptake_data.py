from __future__ import annotations

import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from reasoning_floor_data import ARCHIVE, NAME, PINS, SCENES, digest, micros

EXPERIMENT = Path("experiments/reasoning")
PRIOR = EXPERIMENT / "reasoning_floor_time_inventory.json"
MANIFEST = SCENES / "manifest.json"
REFERENCE = re.compile(r"id\(([^)]+)\)")
GAP = 4_000_000
WINDOW = 800_000
GUARD = 80_000


def partitions():
    for source in (MANIFEST, ARCHIVE):
        if digest(source) != PINS[source]:
            raise ValueError("Unexpected AMI source")
    prior = json.loads(PRIOR.read_text())["partitions"]
    result = {"fit": [], "calibrate": [], "held": []}
    for row in json.loads(MANIFEST.read_text()):
        part = next(
            (p for p in ("fit", "calibrate") if row["team"] in prior[p]["groups"]), None
        )
        if part and row["split"] != "train":
            raise ValueError("Refusing to train on prior validation or test")
        if part is None:
            if row["split"] not in ("validation", "test"):
                continue
            part = "held"
        result[part].append(
            {
                k: row[k]
                for k in ("team", "meeting", "speakers", "samples", "ticks", "split")
            }
        )
    seen = set()
    for rows in result.values():
        group = {p for r in rows for p in r["speakers"].values()}
        if not group or "" in group or group & seen:
            raise ValueError("Missing or repeated identities across splits")
        seen.update(group)
    return result


@dataclass(frozen=True, slots=True)
class Event:
    key: str
    channel: str
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class Question:
    words: tuple[Event, ...]

    @property
    def first(self):
        return self.words[0]

    @property
    def last(self):
        return self.words[-1]

    @property
    def window_start(self):
        return max(self.first.start, self.last.end - WINDOW)

    @property
    def frame_range(self):
        return (self.window_start + 19_999) // 20_000 + 1, (
            self.last.end - GUARD
        ) // 20_000


@dataclass(slots=True)
class Transcript:
    events: list[Event]
    questions: list[Question]
    ids: dict[str, list[str]]
    counts: Counter


def eligibility(words, clip_end):
    if not words:
        return "empty"
    if any(w is None or not w.text for w in words):
        return "untimed"
    start, end = words[0].start, words[-1].end
    if not 240_000 <= end - start <= 8_000_000:
        return "duration"
    if any(not 0 <= w.start <= w.end <= end or w.start < start for w in words):
        return "backwards"
    if any(
        b.start < a.start or b.start - a.end > 1_000_000 for a, b in pairwise(words)
    ):
        return "discontinuous"
    return "short_recording" if end + GAP > clip_end else None


def transcript(z, row):
    events, candidates, ids, counts = [], [], {}, Counter()
    for ch in sorted(row["speakers"]):
        nodes = ET.fromstring(z.read(f"words/{row['meeting']}.{ch}.words.xml"))
        ids[ch] = [x.attrib[NAME] for x in nodes]
        if len(set(ids[ch])) != len(ids[ch]):
            raise ValueError("Repeated word reference")
        words = []
        for el in nodes:
            if el.tag == "w" and el.get("punc") == "true":
                if el.text in (".", "?", "-", "!"):
                    if el.text == "?":
                        counts["offered"] += 1
                        reason = eligibility(
                            words, row["samples"] * 1_000_000 // 16_000
                        )
                        if reason:
                            counts[reason] += 1
                        else:
                            candidates.append(Question(tuple(words)))
                    words = []
                continue
            if el.tag not in ("w", "vocalsound"):
                continue
            start, end = micros(el.get("starttime")), micros(el.get("endtime"))
            word = el.tag == "w"
            event = None
            if 0 <= start <= end:
                event = Event(
                    el.attrib[NAME],
                    ch,
                    start,
                    end,
                    (el.text or "").lower().strip() if word else "",
                )
                events.append(event)
            if word:
                words.append(event)
    events.sort(key=lambda w: (w.start, w.end, w.key))
    candidates.sort(key=lambda q: (q.last.end, q.last.key))
    clean = []
    for ch in ids:
        other = [e for e in events if e.channel != ch]
        starts = [e.start for e in other]
        ends = []
        for event in other:
            ends.append(max(ends[-1] if ends else 0, event.end))
        for q in candidates:
            if q.last.channel != ch:
                continue
            i = bisect_left(starts, q.last.end)
            if i and ends[i - 1] > q.window_start:
                counts["overlap"] += 1
                continue
            clean.append(q)
    counts["admitted"] = len(clean)
    if counts["offered"] != sum(counts.values()) - counts["offered"]:
        raise ValueError("Unaccounted questions")
    return Transcript(
        events, sorted(clean, key=lambda q: (q.last.end, q.last.key)), ids, counts
    )


@dataclass(frozen=True, slots=True)
class Act:
    key: str
    code: int
    first: Event
    last: Event


def refs(node, role):
    return [
        k
        for el in node
        if el.get("role") == role
        for k in REFERENCE.findall(el.get("href", ""))
    ]


def annotations(z, row, source, *, released=False):
    if row["split"] != "train" and not released:
        raise ValueError("Unreleased act annotations")
    tokens = {e.key: e for e in source.events if e.text}
    mapping = {}
    for ch, keys in source.ids.items():
        positions = {k: i for i, k in enumerate(keys)}
        nodes = ET.fromstring(
            z.read(f"dialogueActs/{row['meeting']}.{ch}.dialog-act.xml")
        )
        for el in nodes:
            codes = refs(el, "da-aspect")
            if len(codes) != 1 or not re.fullmatch(r"ami_da_[0-9]+", codes[0]):
                continue
            items = []
            for child in el:
                if child.tag.endswith("child"):
                    idx = REFERENCE.findall(child.get("href", ""))
                    if not 1 <= len(idx) <= 2 or positions[idx[0]] > positions[idx[-1]]:
                        raise ValueError("Invalid act boundary")
                    sub = keys[positions[idx[0]] : positions[idx[-1]] + 1]
                    items.extend(tokens[k] for k in sub if k in tokens)
            if not items:
                continue
            act = Act(
                el.attrib[NAME], int(codes[0].split("_")[-1]), items[0], items[-1]
            )
            for token in items:
                if mapping.setdefault(token.key, act) != act:
                    mapping[token.key] = None
    pairs = ET.fromstring(z.read(f"dialogueActs/{row['meeting']}.adjacency-pairs.xml"))
    links = {
        (a, b) for el in pairs for a in refs(el, "source") for b in refs(el, "target")
    }
    return mapping, links


def category(code):
    if code == 1:
        return "backchannel"
    if code in (2, 3):
        return "stall_fragment"
    if code == 4:
        return "inform"
    if code in (5, 8, 11, 13):
        return "elicit"
    if code in (6, 7):
        return "proposal"
    if code == 9:
        return "assess"
    return "other"


@dataclass(frozen=True, slots=True)
class Response:
    outcome: str
    source: int = 0
    target: int = 0
    delay: int = -1
    linked: bool = False
    source_id: str = ""
    target_id: str = ""

    @property
    def route(self):
        if not self.linked or self.delay < 100_000:
            return -1
        return {4: 0, 9: 1}.get(self.target, -1)


def next_response(q, tokens, starts, acts, links):
    source = acts.get(q.last.key)
    if source and source.last.key != q.last.key:
        source = None
    origin = {"source": source.code, "source_id": source.key} if source else {}
    end = q.last.end
    i = bisect_left(starts, end)
    while i < len(tokens) and tokens[i].key == q.last.key:
        i += 1
    if i == len(tokens) or starts[i] - end > GAP:
        return Response("silence", **origin)
    stop = bisect_right(starts, starts[i])
    first = tokens[i]
    if len({w.channel for w in tokens[i:stop]}) != 1:
        return Response("tie", **origin)
    if first.channel == q.last.channel:
        return Response("self", **origin)
    target = acts.get(first.key)
    if not target or target.first.key != first.key:
        return Response("unaligned", **origin)
    return Response(
        category(target.code),
        **origin,
        target=target.code,
        delay=first.start - end,
        linked=bool(source and (source.key, target.key) in links),
        target_id=target.key,
    )


def labels(z, row, source, *, released=False):
    mapping, links = annotations(z, row, source, released=released)
    tokens = [e for e in source.events if e.text]
    starts = [e.start for e in tokens]
    return [next_response(q, tokens, starts, mapping, links) for q in source.questions]


def inventory(z, rows):
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Only fitting data for support analysis")
    counts, observed, linked, tight = Counter(), Counter(), Counter(), Counter()
    eligible = defaultdict(Counter)
    auxiliary = Counter()
    for row in rows:
        source = transcript(z, row)
        counts.update(source.counts)
        for r in labels(z, row, source):
            observed[r.outcome] += 1
            if r.linked:
                linked[r.outcome] += 1
            if r.route >= 0:
                eligible[row["team"]][r.outcome] += 1
            if r.source in (5, 11):
                auxiliary[str(r.source)] += 1
            if 0 <= r.delay < 100_000:
                tight[r.outcome] += 1
    return {
        "questions": counts,
        "observed": observed,
        "linked": linked,
        "under_100ms": tight,
        "eligible_by_team": eligible,
        "source_auxiliary": auxiliary,
    }


def inspect(stage):
    groups = partitions()
    with ZipFile(ARCHIVE) as z:
        if stage == "schema":
            for group, rows in groups.items():
                print(
                    group,
                    len(rows),
                    len({r["team"] for r in rows}),
                    sum(
                        (SCENES / "causal" / (r["meeting"] + ".npy")).is_file()
                        for r in rows
                    ),
                )
            for name in ("ontologies/ap-types.xml", "ontologies/da-types.xml"):
                print(
                    name,
                    [
                        (e.get(NAME), e.get("gloss"))
                        for e in ET.fromstring(z.read(name)).iter()
                        if e.get("gloss")
                    ],
                )
            return
        print(json.dumps(inventory(z, groups["fit"]), sort_keys=True))
