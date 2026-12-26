from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import statistics
import sys
import wave
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass

from scripts.maptask_download import (
    ARCHIVE,
    PLAN,
    ROOT,
    SOURCE,
    WORK,
    audio_path,
    checksum,
    dialogues,
    inspect,
    save,
)

HZ = 20000
NXT = "maptaskv2-2/"
LEXEME = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")
ACTS = {
    "check",
    "align",
    "query_yn",
    "query_w",
    "instruct",
    "explain",
    "acknowledge",
    "reply_y",
    "reply_n",
    "reply_w",
    "clarify",
    "ready",
    "uncodable",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(row):
    return (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode()


def name(key):
    return sha(("MapTask_v2.2/" + key).encode())[:24]


def xml(archive, path):
    info = archive.getinfo(NXT + "Data/" + path)
    if info.file_size > 1_000_000:
        raise ValueError("Unexpected annotation size")
    return ET.fromstring(archive.read(info))


def partitions(z):
    spec = PLAN["annotations"]
    for path, key in (("00LICENSE.txt", "license_sha256"), ("00README.txt", "readme_sha256")):
        if sha(z.read(NXT + path)) != spec[key]:
            raise ValueError("Unexpected licensing metadata")
    people = {
        p.get("id"): tuple(p.get(k, "").casefold() for k in ("name", "age", "gender", "birthplace"))
        for p in xml(z, "corpus-resources/maptask-participants.xml")
    }
    ownership = {}
    seen = defaultdict(lambda: defaultdict(set))
    sources = {}
    for c in xml(z, "corpus-resources/maptask-corpus.xml"):
        d = c.attrib["id"]
        quad = int(c.attrib["quad"])
        (part,) = [k for k, split in PLAN["split"].items() if quad in split["quads"]]
        if d in sources or d not in dialogues(part):
            raise ValueError("Incorrect dialogue identity")
        roles = {}
        for p in c:
            match = re.fullmatch(r"maptask-participants\.xml#id\(([^)]+)\)", p.attrib["href"])
            if not match:
                raise ValueError("Unresolved speaker link")
            speaker = match[1]
            roles[p.attrib["role"]] = name(speaker)
            attrs = {
                "speakers": speaker,
                "identity": people[speaker],
                "maps": c.attrib["map"],
                "dialogues": d,
                "quads": quad,
            }
            for kind, key in attrs.items():
                if ownership.setdefault((kind, key), part) != part:
                    raise ValueError("Cross-partition " + kind)
                seen[part][kind].add(key)
        if set(roles) != {"g", "f"} or roles["g"] == roles["f"]:
            raise ValueError("Incorrect speaker pairing")
        sources[d] = {"speaker": roles, "dialogue": d, "group": d[:3], "map": c.attrib["map"], "split": part}
    for part, expected in PLAN["split"].items():
        for field in ("speakers", "maps", "dialogues"):
            if len(seen[part][field]) != expected[field]:
                raise ValueError("Inconsistent partition size")
    return sources


@dataclass(frozen=True)
class Move:
    role: str
    act: str
    units: tuple

    @property
    def start(self):
        return self.units[0][0]

    @property
    def end(self):
        return self.units[-1][1]

    @property
    def words(self):
        return [w for _, _, words in self.units for w in words]


def extract_moves(d, role, timing, labels):
    unit_ids = {u.attrib["id"]: i for i, u in enumerate(timing)}
    if len(unit_ids) != len(timing):
        raise ValueError("Duplicate timing identity")
    units = [
        (
            round(HZ * float(u.attrib["start"])),
            round(HZ * float(u.attrib["end"])),
            LEXEME.findall((u.text or "").casefold().replace("’", "'")),
        )
        if u.tag == "tu"
        else None
        for u in timing
    ]
    prefix = f"{d}.{role}.timed-units.xml#"
    output = []
    for m in labels:
        if m.tag == "ims":
            continue
        if m.tag != "move" or len(m) != 1 or m.attrib["label"] not in ACTS:
            raise ValueError("Unexpected move structure")
        pointer = m[0].attrib["href"]
        target = re.fullmatch(r"id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?", pointer.removeprefix(prefix))
        if not pointer.startswith(prefix) or target is None:
            raise ValueError("Invalid timing link")
        lo = unit_ids[target[1]]
        hi = unit_ids[target[2] or target[1]]
        span = tuple(u for u in units[lo : hi + 1] if u is not None)
        if not span:
            raise ValueError("Empty annotation interval")
        output.append(Move(role, m.attrib["label"], span))
    return output, [(v[0], v[1]) for v in units if v and v[1] > v[0]]


def dialogue(z, d):
    moves = []
    intervals = {}
    for role in ("g", "f"):
        timing = xml(z, f"timed-units/{d}.{role}.timed-units.xml")
        labels = xml(z, f"moves/{d}.{role}.moves.xml")
        group, intervals[role] = extract_moves(d, role, timing, labels)
        moves.extend(group)
    return sorted(moves, key=lambda m: (m.start, m.end, m.role)), intervals


def overlapping(intervals, start, end):
    return sum(max(0, min(end, b) - max(start, a)) for a, b in intervals if a < end and b > start)


def opposite(role):
    return "f" if role == "g" else "g"


def next_response(m, moves):
    if any(x.role != m.role and x.start < m.end < x.end for x in moves):
        return None, "already_speaking"
    upcoming = [x for x in moves if x.start >= m.end and x is not m]
    if not upcoming:
        return None, "last"
    if len(upcoming) > 1 and upcoming[0].start == upcoming[1].start:
        return None, "simultaneous"
    if upcoming[0].role == m.role:
        return None, "same_speaker"
    return upcoming[0].act, "partner"


def binary(act, positive):
    if act in positive:
        return 1
    return 0 if act == "acknowledge" else None


def annotation(m, moves):
    following, status = next_response(m, moves)
    return {
        "act": m.act,
        "target": binary(m.act, {"check", "align"}),
        "next_act": following,
        "next_reply": binary(following, {"reply_y", "reply_n", "reply_w", "clarify"}),
        "next_status": status,
    }


def exclusion(m):
    if any(a < 0 or b <= a or a < m.start or b > m.end or not words for a, b, words in m.units):
        return "bad_time_or_unit"
    if not 1 <= len(m.words) <= 8:
        return "length"
    if not 2000 <= m.end - m.start <= 64000:
        return "duration"
    return None


def example(m, moves, intervals, info):
    d = info["dialogue"]
    key = name(f"{d}/{m.role}/{m.start}/{m.end}")
    n = m.end - m.start
    meta = {
        "id": key,
        "speaker": info["speaker"][m.role],
        "role": m.role,
        "dialogue": d,
        "map": info["map"],
        "group": info["group"],
        "frames": n,
        "sample_rate": HZ,
        "duration_ms": n / 20,
        "word_spans": [[a - m.start, b - m.start] for a, b, ws in m.units for _ in ws],
        "overlap_frames": overlapping(intervals[opposite(m.role)], m.start, m.end),
    }
    return {"id": key, "text": " ".join(m.words)}, meta, {"id": key, **annotation(m, moves)}


class ChannelIsolationError(ValueError):
    def __init__(self, stats):
        super().__init__("Unverified channel isolation")
        self.stats = stats


def assignment(audio, intervals, available=None):
    if sys.byteorder != "little":
        raise RuntimeError("Expected native little-endian PCM")
    if available is None:
        available = audio.getnframes()
    stats = {}
    for role in ("g", "f"):
        scores = []
        for lo, hi in intervals[role]:
            mid = (lo + hi) // 2
            a, b = mid - 600, mid + 600
            if hi - lo < 1400 or a < 0 or b > available:
                continue
            if any(x < b and y > a for x, y in intervals[opposite(role)]):
                continue
            audio.setpos(a)
            pcm = memoryview(audio.readframes(b - a)).cast("h")
            left, right = [1 + sum(x * x for x in pcm[i::16]) for i in (0, 1)]
            scores.append(10 * math.log10(left / right))
        if len(scores) < 10:
            stats[role] = {"windows": len(scores)}
            raise ChannelIsolationError(stats)
        median = statistics.median(scores)
        congruent = sum((x > 0) == (median > 0) for x in scores) / len(scores)
        stats[role] = {
            "channel": int(median < 0),
            "windows": len(scores),
            "median_db": round(median, 4),
            "agreement": round(congruent, 4),
        }
    if stats["g"]["channel"] == stats["f"]["channel"] or any(
        abs(x["median_db"]) < 3 or x["agreement"] < 0.70 for x in stats.values()
    ):
        raise ChannelIsolationError(stats)
    return stats


def isolate(audio, start, end, channel):
    if not 0 <= start < end <= audio.getnframes() or channel not in (0, 1):
        raise ValueError("Invalid source bounds")
    audio.setpos(start)
    signal = memoryview(audio.readframes(end - start)).cast("h")[channel::2].tobytes()
    if len(signal) != 2 * (end - start) or not any(signal):
        raise ValueError("Missing speech")
    sink = io.BytesIO()
    with wave.open(sink, "wb") as out:
        out.setparams((1, 2, HZ, 0, "NONE", "NONE"))
        out.writeframes(signal)
    return sink.getvalue()


def summarize(rows, part):
    data = Counter()
    paired = defaultdict(Counter)
    for values in rows.values():
        text, meta, label = map(json.loads, values[:3])
        data["moves"] += 1
        data["samples"] += meta["frames"]
        data["word_overlap"] += int(meta["overlap_frames"] > 0)
        data["reply_pool"] += int(label["next_reply"] is not None)
        if part != "test":
            data["act_" + label["act"]] += 1
        if label["target"] is not None:
            data["primary_pool"] += 1
            keys = (text["text"], meta["speaker"], meta["role"], meta["dialogue"])
            for i in range(1, 5):
                paired[keys[:i]][label["target"]] += 1
    for key, tally in paired.items():
        kind = ("text", "speaker", "role", "dialogue")[len(key) - 1]
        data["available_pairs_" + kind] += min(tally[0], tally[1])
    return dict(sorted(data.items()))


def build(z, metadata, part, pilot=False, inventory=False):
    if pilot and part != "train":
        raise ValueError("Pilot must use training speakers")
    folder = WORK / ("pilot" if pilot else part)
    files = SOURCE / (part + ".json")
    expected = {} if pilot or inventory else json.loads(files.read_bytes())
    rows = {}
    digests = set()
    removed = Counter()
    diagnostics = {}
    for index, d in enumerate(dialogues(part)):
        if pilot and index >= 2:
            break
        moves, intervals = dialogue(z, d)
        info = metadata[d]
        wanted = []
        for m in moves:
            reason = exclusion(m)
            if reason:
                removed[reason] += 1
            else:
                wanted.append(m)
        if inventory:
            for m in wanted:
                row = example(m, moves, intervals, info)
                if row[0]["id"] in rows:
                    raise ValueError("Duplicate time interval")
                rows[row[0]["id"]] = tuple(map(encode, row))
            continue
        raw = audio_path(d)
        available = inspect(raw)
        if not pilot and (checksum(raw) != expected[d]["sha256"] or available != expected[d]["frames"]):
            raise ValueError("Source WAV changed")
        with wave.open(str(raw), "rb") as audio:
            try:
                channels = assignment(audio, intervals, available)
            except ChannelIsolationError as err:
                diagnostics[d] = {"rejected": "channel_isolation", "windows": err.stats}
                removed["channel_isolation"] += len(wanted)
                continue
            if available < audio.getnframes():
                channels["physical_frames"] = available
                channels["declared_frames"] = audio.getnframes()
                moves = [m for m in moves if m.end <= available]
            diagnostics[d] = channels
            for m in wanted:
                if m.end > available:
                    removed["outside_source"] += 1
                    continue
                row = example(m, moves, intervals, info)
                k = row[0]["id"]
                payload = isolate(audio, m.start, m.end, channels[m.role]["channel"])
                digest = sha(payload)
                if k in rows or digest in digests:
                    raise ValueError("Duplicate recording")
                digests.add(digest)
                path = WORK / "audio" / (k + ".wav")
                save(path, payload)
                manifest = {"id": k, "path": str(path.relative_to(ROOT)), "sha256": digest}
                rows[k] = tuple(map(encode, (*row, manifest)))
    counts = summarize(rows, part)
    summary = {"part": folder.name, "counts": counts, "excluded": dict(removed)}
    if not inventory:
        keys = sorted(rows)
        summary["sha256"] = {}
        for i, kind in enumerate(("neutral", "metadata", "labels", "manifest")):
            path = folder / (kind + ".jsonl")
            if kind == "labels" and part == "test":
                path = WORK / "private" / "test.jsonl"
            save(path, b"".join(rows[k][i] for k in keys))
            summary["sha256"][kind] = checksum(path)
        save(folder / "channels.json", encode(diagnostics))
        summary["sha256"]["channels"] = checksum(folder / "channels.json")
        save(folder / "integrity.json", (json.dumps(summary, sort_keys=True, indent=2) + "\n").encode())
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", action="append", choices=tuple(PLAN["split"]))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--inventory", action="store_true")
    args = p.parse_args()
    if checksum(ARCHIVE) != PLAN["annotations"]["sha256"]:
        raise ValueError("Annotation archive checksum mismatch")
    with zipfile.ZipFile(ARCHIVE) as z:
        metadata = partitions(z)
        for part in ["train"] if args.pilot else args.split or PLAN["split"]:
            summary = build(z, metadata, part, pilot=args.pilot, inventory=args.inventory)
            print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
