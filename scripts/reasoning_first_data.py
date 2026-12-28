from __future__ import annotations

import math
import re
import zipfile
from collections import defaultdict
from itertools import groupby
from xml.etree import ElementTree

from scripts.reasoning_direct_store import ROOT, parse, require, sha

PLAN = ROOT / "experiments/reasoning/first_action/protocol.json"
PIN = "1c8878076675bd42756a48b58f42b3534f2e7e537c085e2a60cd03151322a437"
DATA = ROOT / "out/maptask"
PRIVATE = ROOT / "out/reasoning/first_action"
PREFIX = "8778b8d250b3ac5aafb45a5d33d9f52cdf759ce5f62d689a13fe21695230aaca"
HZ = 20_000
FRAME = 640
QUIET = 7
FRAME_NS = 32_000_000
EVENTS = ("endpoint", "hold", "backchannel")
WORDS = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def target(status, following):
    if status == "partner":
        if following in {"reply_y", "reply_n", "reply_w", "clarify"}:
            return "endpoint"
        if not following:
            raise ValueError("Missing partner response")
        return "backchannel" if following == "acknowledge" else None
    if status == "same_speaker" and following is None:
        return "hold"
    if status in {"already_speaking", "simultaneous", "last"} and following is None:
        return None
    raise ValueError("Inconsistent next move")


def voiced_frames(samples):
    if samples <= 0:
        raise ValueError("Missing source span")
    return (samples + FRAME - 1) // FRAME


def due(samples):
    return FRAME * (voiced_frames(samples) + QUIET)


def clocks(samples, gap_samples, callback_ns):
    if callback_ns < 0:
        raise ValueError("Invalid elapsed time")
    native = "met" if callback_ns < FRAME_NS else "late"
    if gap_samples is None:
        return native, "censored"
    slack = samples + gap_samples - due(samples)
    if slack <= 0:
        return native, "early"
    return native, "met" if callback_ns * HZ < slack * 1_000_000_000 else "late"


def checked(path, digest):
    require(path.resolve() == path and path.is_file(), "Unsafe or missing input")
    raw = path.read_bytes()
    require(sha(raw) == digest, "Unexpected input bytes")
    return raw


def plan():
    return parse(checked(PLAN, PIN))


def partition(part):
    require(part in ("train", "dev"), "Unapproved partition")
    spec = plan()["provenance"][part]
    info = parse(checked(DATA / part / "integrity.json", spec["integrity"]))
    require(info["part"] == part and info["counts"]["moves"] == spec["moves"], "Split mismatch")
    return info


def _table(part, key, metadata):
    raw = checked(DATA / part / (key + ".jsonl"), metadata["sha256"][key])
    return map(parse, raw.splitlines())


def records(part):
    info = partition(part)
    rows = []
    for meta, words in zip(_table(part, "metadata", info), _table(part, "neutral", info), strict=True):
        require(set(words) == {"id", "text"} and words["id"] == meta["id"], "Invalid text order")
        require(meta["sample_rate"] == HZ and 2000 <= meta["frames"] <= 64000, "Invalid span")
        require(meta["role"] in ("g", "f") and meta["dialogue"][:3] == meta["group"], "Invalid grouping")
        require(len(meta["word_spans"]) == len(words["text"].split()), "Missing word intervals")
        row = {k: meta[k] for k in ("speaker", "role", "dialogue", "map", "group", "frames", "word_spans")}
        rows.append(row | words)
    spec = plan()["provenance"][part]
    require(len(rows) == spec["moves"], "Incomplete partition")
    require(len({r["dialogue"] for r in rows}) == spec["dialogues"], "Missing dialogue")
    require([r["id"] for r in rows] == sorted({r["id"] for r in rows}), "Duplicate or unordered IDs")
    return rows


def histories(part, rows):
    require(part in ("train", "dev"), "Unapproved history partition")
    digest = plan()["provenance"][part]["history"]
    prior = parse(checked(DATA / "context" / (part + ".json"), digest))
    require(prior["protocol"] == PREFIX and prior["ids"] == [r["id"] for r in rows], "Invalid prefix order")
    require(len(prior["histories"]) == len(rows), "Incomplete history")
    for pair in prior["histories"]:
        require(set(pair) == {"self", "partner"}, "Invalid channels")
        for item in pair.values():
            require(set(item) == {"text", "gap", "silence", "span", "occupancy"}, "Unexpected history field")
            require(len(item["text"].split()) <= 8 and len(item["occupancy"]) == 3, "Invalid history prefix")
    return prior["histories"]


def observations(part, rows):
    info = partition(part)
    joined = []
    for row, label in zip(rows, _table(part, "labels", info), strict=True):
        require(label["id"] == row["id"], "Unpaired label")
        event = target(label["next_status"], label["next_act"])
        binary = {"endpoint": 1, "backchannel": 0}.get(event)
        require(binary == label["next_reply"], "Inconsistent target")
        joined.append(row | dict(event=event, next_reply=binary, status=label["next_status"]))
    return joined


def read_units(archive, allow, dialogue, role, receipts=None):
    require(dialogue in allow and re.fullmatch(r"q[a-z0-9]+", dialogue) and role in ("f", "g"), "Out of scope")
    name = f"maptaskv2-2/Data/timed-units/{dialogue}.{role}.timed-units.xml"
    info = archive.getinfo(name)
    require(0 < info.file_size <= 1_000_000, "Unexpected unit member size")
    raw = archive.read(info)
    require(b"<!ENTITY" not in raw.upper(), "Unsupported XML declaration")
    if receipts is not None:
        require(name not in receipts, "Duplicate member access")
        receipts[name] = sha(raw)
    result = []
    for unit in ElementTree.fromstring(raw):
        if unit.tag == "tu":
            a, b = (round(float(unit.attrib[k]) * HZ) for k in ("start", "end"))
            words = tuple(WORDS.findall((unit.text or "").casefold().replace("’", "'")))
            if 0 <= a < b:
                result.append((a, b, words))
    require(result, "No positive timed units")
    return sorted(result)


def timing(row, own, other):
    text = row["text"].split()
    dialogue, role, n = row["dialogue"], row["role"], row["frames"]
    starts = {a for a, _, ws in own if ws and ws[0] == text[0]}
    possible = [a for a in starts if sha(f"MapTask_v2.2/{dialogue}/{role}/{a}/{a + n}".encode())[:24] == row["id"]]
    require(len(possible) == 1, "Missing or ambiguous onset")
    a = possible[0]
    b = a + n
    spans = row.get("word_spans")
    if spans is None:
        spans = [[x - a, y - a] for x, y, ws in own if a <= x and y <= b for _ in ws]
    require(len(spans) == len(text) and spans[0][0] == 0 and spans[-1][1] == n, "Unverified duration")
    for (x, y), group in groupby(zip(spans, text, strict=True), key=lambda pair: tuple(pair[0])):
        phrase = tuple(word for _, word in group)
        require(0 <= x < y <= n and own.count((a + x, a + y, phrase)) == 1, "Unverified word span")
    gate = a + due(n)
    if any(x < b < y for x, y, _ in other):
        return gate, None, "already_speaking"
    if any(x < b < y for x, y, _ in own):
        return gate, None, "conflicting_source"
    future = [(x, name) for units, name in ((own, "same_speaker"), (other, "partner"))
              for x, _, _ in units if x >= b]
    if not future:
        return gate, None, "last"
    first, channel = min(future)
    if sum(x == first for x, _ in future) != 1:
        return gate, None, "simultaneous"
    if dialogue == "q6ec2" and max(first, gate) >= 1921013:
        return gate, None, "truncation"
    return gate, first - b, channel


def clock_join(part):
    rows = records(part)
    groups = defaultdict(list)
    for row in rows:
        groups[row["dialogue"]].append(row)
    ledger, clocks_by_id, ordering = {}, {}, []
    source = ROOT / plan()["provenance"]["annotation_archive"]
    require(source.resolve() == source, "Invalid archive path")
    with zipfile.ZipFile(source) as archive:
        for dialogue, examples in sorted(groups.items()):
            units = {r: read_units(archive, groups, dialogue, r, ledger) for r in ("f", "g")}
            ordered = defaultdict(list)
            for row in examples:
                role = row["role"]
                other = units["g" if role == "f" else "f"]
                try:
                    gate, gap, status = timing(row, units[role], other)
                except ValueError:
                    gap, status = None, "missing_correspondence"
                else:
                    ordered[role].append((gate, row["id"]))
                clocks_by_id[row["id"]] = dict(gap=gap, status=status)
            for events in ordered.values():
                events.sort()
                sequence = []
                last = None
                for gate, key in events:
                    require(gate != last, "Simultaneous callbacks for one actor")
                    sequence.append([key, 0 if last is None else gate - last])
                    last = gate
                ordering.append(sequence)
    require(len(clocks_by_id) == len(rows) and len(ledger) == 2 * len(groups), "Incomplete clocks")
    return dict(members=ledger, outcomes=clocks_by_id), ordering


def matched(rows, ratio=None):
    buckets = defaultdict(lambda: ([], []))
    for row in rows:
        if row["next_reply"] is not None:
            group = (row["text"], row["speaker"], row["role"])
            buckets[group][row["next_reply"]].append((row["frames"], row["id"]))
    pairs = []
    for negative, positive in buckets.values():
        left, right = sorted(positive), sorted(negative)
        previous = [(0, 0.0)] * (len(right) + 1)
        trace = []
        for a, _ in left:
            row = [(0, 0.0)]
            trace.append(bytearray(len(right) + 1))
            for j, (b, _) in enumerate(right, 1):
                best = previous[j]
                if row[-1] > best:
                    best = row[-1]
                    trace[-1][j] = 1
                if ratio is None or max(a, b) <= ratio * min(a, b):
                    count, cost = previous[j - 1]
                    option = count + 1, cost - abs(math.log(a / b))
                    if option > best:
                        best = option
                        trace[-1][j] = 2
                row.append(best)
            previous = row
        i, j = len(left), len(right)
        selected = []
        while i and j:
            step = trace[i - 1][j]
            if step == 2:
                selected.append((left[i - 1][1], right[j - 1][1]))
            i -= step != 1
            j -= step != 0
        pairs.extend(reversed(selected))
    return pairs
