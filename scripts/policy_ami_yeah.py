from __future__ import annotations

import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from scripts import reasoning_floor_data as floor

PLAN = floor.ROOT / "experiments/policy/ami_yeah/protocol.json"
OUT = floor.ROOT / "out/policy/ami_yeah"
CLOCKS = ("offset", "landmark", "trim")
ROLES = ("backchannel", "assessment", "other")
REF = re.compile(r"id\(([^)]+)\)")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def disjoint(entries):
    meetings, teams, people = set(), {}, {}
    for row in entries:
        part, split = row["part"], row["split"]
        team, episode = row["team"], row["meeting"]
        require(part in floor.PARTS and split in ("train", "validation"), "unregistered split")
        require(part == "evaluation" or split == "train", "training on validation")
        require(episode and episode not in meetings, "repeated meeting")
        meetings.add(episode)
        require(team and teams.setdefault(team, (part, split)) == (part, split), "team crosses splits")
        identities = row["speakers"].values()
        require(identities and len(set(identities)) == len(identities), "duplicate speaker channel")
        for person in identities:
            require(person and people.setdefault(person, team) == team, "speaker crosses teams")


def partitions(spec):
    pins = spec["sources"]
    expected = {
        floor.ARCHIVE: pins["ami_public_manual_1.6.2"],
        floor.SCENES / "manifest.json": pins["scenario_manifest"],
        floor.BASE / "manifest.json": pins["nonscenario_manifest_for_identity_only"],
        floor.SSL: pins["listed_ssl"],
    }
    require(expected == floor.PINS, "source pins changed")
    require(floor.digest(floor.INVENTORY) == pins["inventory"], "membership changed")
    require(floor.digest(floor.INDEX) == pins["windows"], "window index changed")
    inventory = json.loads(floor.INVENTORY.read_bytes())
    require(inventory["held_overlap_with_listed_ami_ssl_speakers"] == 0, "pretraining overlap")
    rows = floor.ordered()
    disjoint(rows)
    for part in floor.PARTS:
        subset = [row for row in rows if row["part"] == part]
        speakers = {person for row in subset for person in row["speakers"].values()}
        teams = {row["team"] for row in subset}
        sizes = spec["split"][part]
        require(sorted(teams) == inventory["teams"][part], "wrong teams")
        require(len(teams) == sizes["teams"] and len(speakers) == sizes["speakers"], "wrong coverage")
    validation = {row["team"] for row in rows if row["split"] == "validation"}
    require(len(validation) == spec["split"]["evaluation_strata"]["validation"], "wrong validation count")
    return rows


def channel(nodes, person, counts):
    keys, events, exact = [], [], set()
    for node in nodes:
        key = node.get(floor.NAME)
        keys.append(key)
        lexical = node.tag == "w" and node.get("punc") != "true"
        if not lexical and node.tag != "vocalsound":
            continue
        text = (node.text or "").strip().casefold() if lexical else ""
        normalized = floor.normalize(node.text) if lexical else ""
        target = text == "yeah"
        counts["all_words"] += int(lexical)
        counts["exact"] += int(target)
        counts["normalized_only"] += int(normalized == "yeah" and not target)
        start, end = floor.micros(node.get("starttime")), floor.micros(node.get("endtime"))
        if not 0 <= start < end:
            counts["invalid_intervals"] += 1
            counts["invalid_exact"] += int(target)
            continue
        events.append(floor.Word(key, person, normalized, start, end))
        if target:
            exact.add(key)
    require(all(keys) and len(set(keys)) == len(keys), "invalid word keys")
    return keys, events, exact


def links(acts, keys, prefix):
    positions = {key: i for i, key in enumerate(keys)}
    require(len(keys) == len(positions) and all(keys), "invalid channel index")
    mapping = {}
    for node in acts:
        children = [item for item in node if item.tag.rsplit("}", 1)[-1] == "child"]
        if not children:
            continue
        pointers = [pointer for pointer in node if pointer.get("role") == "da-aspect"]
        codes = REF.findall(pointers[0].get("href", "")) if len(pointers) == 1 else []
        role = "invalid_role"
        if len(codes) == 1 and re.fullmatch(r"ami_da_[0-9]+", codes[0]):
            role = {1: "backchannel", 9: "assessment"}.get(int(codes[0].split("_")[-1]), "other")
        act = node.get(floor.NAME)
        require(act, "missing act identity")
        for child in children:
            file, marker, targets = child.get("href", "").partition("#")
            require(marker and (not file or Path(file).name == f"{prefix}.words.xml"), "cross-channel act")
            ids = REF.findall(targets)
            require(1 <= len(ids) <= 2 and all(k in positions for k in ids), "unknown act span")
            require(targets == "..".join(f"id({key})" for key in ids), "malformed reference")
            a, b = positions[ids[0]], positions[ids[-1]]
            require(a <= b, "reversed act span")
            for key in keys[a : b + 1]:
                if mapping.setdefault(key, (act, role)) != (act, role):
                    mapping[key] = (None, "ambiguous")
    return {key: value[1] for key, value in mapping.items()}


def fit_roles(source, row, channels):
    require(row["part"] == "fit" and row["split"] == "train", "sealed roles")
    roles = {}
    for agent, keys in channels.items():
        prefix = f"{row['meeting']}.{agent}"
        acts = ElementTree.fromstring(source.read(f"dialogueActs/{prefix}.dialog-act.xml"))
        roles.update(links(acts, keys, prefix))
    return roles


def transcript(source, row, counts):
    events, exact, channels = [], set(), {}
    for agent, person in sorted(row["speakers"].items()):
        prefix = f"{row['meeting']}.{agent}"
        nodes = ElementTree.fromstring(source.read(f"words/{prefix}.words.xml"))
        keys, items, selected = channel(nodes, person, counts)
        channels[agent] = keys
        events.extend(items)
        exact.update(selected)
    require(len(set().union(*channels.values())) == sum(map(len, channels.values())), "channel key collision")
    events.sort(key=lambda w: (w.start, w.end, w.key))
    return events, exact, channels


def replay(row, events, stream):
    cached = set()
    for _, word in floor.candidates(events, row["samples"], Counter()):
        require(json.loads(stream.readline()) == floor.window(row, word), "prior window changed")
        require(word.key not in cached, "duplicate cached anchor")
        cached.add(word.key)
    return cached


def triggers(events, exact):
    latest = {}
    previous = -1
    for start, batch in groupby(events, key=lambda w: w.start):
        require(start > previous, "unsorted activity")
        previous = start
        group = list(batch)
        for word in group:
            if word.key not in exact:
                continue
            if latest.get(word.speaker, -floor.HISTORY) > start - floor.SILENCE:
                reason = "ongoing_self"
            elif not any(end > start - floor.HISTORY for speaker, end in latest.items() if speaker != word.speaker):
                reason = "no_recent_partner"
            else:
                reason = "admitted"
            yield word, reason
        for item in group:
            latest[item.speaker] = max(item.end, latest.get(item.speaker, -1))


@dataclass(frozen=True, slots=True)
class Prefix:
    cut: int
    first: int
    stop: int
    overlap: bool
    issue: str | None


def cutoff(word, clock):
    require(clock in CLOCKS, "unsupported cutoff")
    if clock == "landmark":
        cut = word.start + 160_000
        return None if word.end < cut else cut
    return word.end if clock == "offset" else max(word.start, word.end - 40_000)


def observe(word, events, frames, clock, *, samples=None):
    cut = cutoff(word, clock)
    if cut is None:
        return None
    first = (word.start + floor.FRAME - 1) // floor.FRAME + 1
    stop = cut // floor.FRAME
    overlap = conflict = False
    for item in events:
        if item.start >= cut:
            break
        if item.key != word.key and item.end > word.start:
            if item.speaker == word.speaker:
                conflict = True
            else:
                overlap = True
    issue = None
    if stop > frames or (samples is not None and cut * 16_000 > samples * floor.CLOCK):
        issue = "outside_audio"
    elif first >= stop:
        issue = "no_complete_frame"
    elif conflict:
        issue = "self_conflict"
    return Prefix(cut, first, stop, overlap, issue)


def pairs(rows):
    buckets = defaultdict(lambda: ([], []))
    for key, meeting, speaker, overlap, elapsed, role in rows:
        if role in ("assessment", "backchannel"):
            group = (meeting, speaker, overlap, elapsed // 40_000)
            buckets[group][int(role == "backchannel")].append(key)
    for group in sorted(buckets):
        first, second = buckets[group]
        yield from zip(sorted(first), sorted(second))


def frame_count(row):
    path = floor.frame_path(row["meeting"])
    count = row["ticks"] * 4
    with path.open("rb") as source:
        header = floor.frame_offset(source, row["ticks"])
    require(path.stat().st_size == header + count * 42 * 2, "wrong frame extent")
    return count


def anchors(events, exact, frames, samples):
    starts = [event.start for event in events]
    index = 0
    for word, reason in triggers(events, exact):
        points = {}
        if reason == "admitted":
            while index < len(events) and events[index].end <= word.start:
                index += 1
            for clock in CLOCKS:
                cut = cutoff(word, clock)
                if cut is None:
                    continue
                stop = bisect_left(starts, cut)
                points[clock] = observe(word, events[index:stop], frames, clock, samples=samples)
        yield word, reason, points


def meeting(source, row, prior, counts, membership, support):
    frames = frame_count(row)
    events, exact, channels = transcript(source, row, counts)
    cached = replay(row, events, prior)
    counts["prior_windows"] += len(cached)
    counts["meetings"] += 1
    fit = row["part"] == "fit"
    roles = fit_roles(source, row, channels) if fit else {}
    matches = {clock: [] for clock in CLOCKS}
    for word, reason, points in anchors(events, exact, frames, row["samples"]):
        counts[reason] += 1
        key = word.opaque
        binding = [key, row["meeting"], row["team"], word.speaker, word.start, reason]
        membership.update(floor.line(binding).encode())
        if reason != "admitted":
            continue
        support["admitted_speakers"].add(word.speaker)
        support["admitted_teams"].add(row["team"])
        support["admitted_meetings"].add(row["meeting"])
        role = roles.get(word.key, "missing")
        if fit:
            counts["fit_role_" + role] += 1
        for clock in CLOCKS:
            point = points.get(clock)
            if point is None:
                counts[clock + "_short"] += 1
                continue
            counts[clock + "_anchors"] += 1
            counts[clock + "_overlap"] += int(point.overlap)
            counts[clock + "_" + (point.issue or "usable")] += 1
            if point.issue is None:
                support[clock + "_usable_speakers"].add(word.speaker)
                support[clock + "_usable_teams"].add(row["team"])
            membership.update(floor.line([key, clock, point.cut, point.first, point.stop,
                                          point.overlap, point.issue]).encode())
            if clock == "offset":
                counts["guided_window"] += int(word.key in cached)
                counts["guided_usable"] += int(word.key in cached and point.issue is None)
            if fit:
                counts[clock + "_fit_" + role] += 1
                matches[clock].append((key, row["meeting"], word.speaker, point.overlap,
                                       point.cut - word.start, role))
    if fit:
        for clock, items in matches.items():
            owners = {item[0]: item[2] for item in items}
            for positive, _ in pairs(items):
                counts[clock + "_fit_pairs"] += 1
                support[clock + "_matched_speakers"].add(owners[positive])
                support[clock + "_matched_teams"].add(row["team"])


def reconcile(counts, part, spec):
    require(counts["prior_windows"] == spec["split"][part]["prior_windows"], "window count changed")
    require(counts["exact"] == sum(counts[name] for name in (
        "admitted", "ongoing_self", "no_recent_partner", "invalid_exact"
    )), "incomplete source denominator")
    if part == "fit":
        roles = sum(value for key, value in counts.items() if key.startswith("fit_role_"))
        require(roles == counts["admitted"], "incomplete fit join")
    for clock in CLOCKS:
        n = counts[clock + "_anchors"]
        require(n + counts[clock + "_short"] == counts["admitted"], "incomplete cutoff denominator")
        require(n == sum(counts[clock + "_" + k] for k in (
            "usable", "self_conflict", "outside_audio", "no_complete_frame"
        )), "unclassified cutoff loss")


def census():
    spec = json.loads(PLAN.read_bytes())
    rows = partitions(spec)
    results = {}
    with ZipFile(floor.ARCHIVE) as source, floor.INDEX.open("rb") as prior:
        for part, group in groupby(rows, key=lambda r: r["part"]):
            counts = Counter()
            membership = sha256()
            support = defaultdict(set)
            for row in group:
                meeting(source, row, prior, counts, membership, support)
            reconcile(counts, part, spec)
            results[part] = {
                "counts": dict(counts),
                "support": {key: len(group) for key, group in support.items()},
                "membership_sha256": membership.hexdigest(),
            }
        require(not prior.read(1) and tuple(results) == floor.PARTS, "incomplete prior replay")
    return {"protocol_sha256": floor.digest(PLAN), "parts": results, "labels_opened": ["fit"],
            "frame_payload_reads": 0, "pretraining_evaluation_speaker_overlap": 0}
