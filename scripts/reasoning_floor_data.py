from __future__ import annotations

import ast
import json
import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/conversation"
SCENES = BASE / "ami_scenario"
ARCHIVE = BASE / "ami_public_manual_1.6.2.zip"
SSL = ROOT / "out/encoder_v6/extended/shards/ssl.json"
CACHE = ROOT / "out/reasoning_floor"
EXPERIMENT = ROOT / "experiments/reasoning"
INDEX = CACHE / "windows.jsonl"
INVENTORY = EXPERIMENT / "reasoning_floor_inventory.json"
PINS = {
    ARCHIVE: "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d",
    BASE
    / "manifest.json": "845a2a63ac16e8ea7431f2b91b6cb6dc2d17c53c7e712fc10edbae7f9323df04",
    SCENES
    / "manifest.json": "1549b88fbd7beeee0823697076b3a92aaa1f2bb9d10697569847ba3b0e6258c1",
    SSL: "3c59a15b37fceb65c504d2c65e2651dbf494511324cc4e20e028f1df526a0d43",
}
NAME = "{http://nite.sourceforge.net/}id"
CLOCK = 1_000_000
FRAME = 20_000
HISTORY = 8_000_000
SILENCE = 200_000
FEEDBACK = frozenset(
    [
        "yeah",
        "yea",
        "yep",
        "yup",
        "yes",
        "aye",
        "mm",
        "mhm",
        "mmhm",
        "mmhmm",
        "uhhuh",
        "hmm",
        "hm",
        "huh",
        "ah",
        "oh",
        "ok",
        "okay",
        "kay",
        "right",
        "alright",
    ]
)
STARTERS = frozenset(["uh", "um", "so", "well", "but", "like"])
VOCAB = tuple(sorted(FEEDBACK | STARTERS))
PARTS = ("fit", "calibration", "evaluation")


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def sha(text):
    return sha256(text.encode()).hexdigest()


def line(row):
    return (
        json.dumps(
            row,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
            sort_keys=True,
        )
        + "\n"
    )


def save(path, value):
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f"Refusing to change {path.name}")
    else:
        with path.open("x") as out:
            out.write(data)


def entries():
    for path, expected in PINS.items():
        if digest(path) != expected:
            raise ValueError(f"Source changed {path.name}")
    records = json.loads(SSL.read_text())["records"]
    scenes = [
        r
        for r in json.loads((SCENES / "manifest.json").read_text())
        if r["split"] in ("train", "validation")
    ]
    natural = json.loads((BASE / "manifest.json").read_text())
    people = {r["meeting"]: set(r["speakers"].values()) for r in scenes + natural}
    seen = set()
    for name, info in records.items():
        if info["source"] in ("ami", "ami_scenario"):
            key = name.removesuffix(".Mix-Headset")
            if key not in people:
                raise ValueError("Unaccounted AMI pretraining identity")
            seen.update(people[key])
    teams = defaultdict(set)
    for row in scenes:
        teams[row["team"]].update(people[row["meeting"]])
    if sum(map(len, teams.values())) != len(set().union(*teams.values())):
        raise ValueError("Overlapping AMI teams")
    candidates = sorted(
        (team for team in teams if teams[team] & seen),
        key=lambda team: sha("floor1/" + team),
    )
    if len(teams) != 30 or len(candidates) != 23:
        raise ValueError("Unexpected speaker population")
    for row in scenes:
        team = row["team"]
        if row["split"] == "validation" and team in candidates:
            raise ValueError("Seen validation speaker")
        part = (
            "evaluation"
            if team not in candidates
            else "calibration"
            if team in candidates[:5]
            else "fit"
        )
        yield row | {"part": part}


def micros(text):
    if text is None or re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text) is None:
        return -1
    seconds, _, fraction = text.partition(".")
    return int(seconds) * CLOCK + int((fraction + "000000")[:6])


def normalize(text):
    return re.sub("[^a-z0-9]", "", (text or "").lower())


@dataclass(frozen=True, slots=True)
class Word:
    key: str
    speaker: str
    text: str
    start: int
    end: int

    @property
    def opaque(self):
        return sha("floor1/" + self.key)[:32]

    @property
    def span(self):
        end = self.end // FRAME
        first = (self.start + FRAME - 1) // FRAME + 1
        return end - ((end - first) // 4) * 4, end


def words(archive, row, counts):
    result = []
    if row["split"] not in ("train", "validation"):
        raise ValueError("Only AMI training and validation inputs are in scope")
    for agent, speaker in sorted(row["speakers"].items()):
        key = row["meeting"] + "." + agent
        root = ElementTree.fromstring(archive.read("words/" + key + ".words.xml"))
        for item in root:
            lexical = item.tag == "w" and item.get("punc") != "true"
            if not lexical and item.tag != "vocalsound":
                continue
            start, end = micros(item.get("starttime")), micros(item.get("endtime"))
            if not 0 <= start < end:
                counts["invalid_word" if lexical else "invalid_vocal"] += 1
                continue
            text = normalize(item.text) if lexical else ""
            counts["timed_words" if text else "other_vocal"] += 1
            result.append(Word(item.attrib[NAME], speaker, text, start, end))
    return sorted(result, key=lambda w: (w.start, w.end, w.key))


def candidates(items, samples, counts):
    latest = defaultdict(lambda: -HISTORY)
    for index, w in enumerate(items):
        quiet = w.start - latest[w.speaker]
        recent = any(
            end > w.start - HISTORY
            for actor, end in latest.items()
            if actor != w.speaker
        )
        latest[w.speaker] = max(latest[w.speaker], w.end)
        if w.text not in VOCAB:
            continue
        counts["in_vocabulary"] += 1
        if not 120_000 <= w.end - w.start <= 1_280_000:
            counts["duration_excluded"] += 1
        elif w.end * 16000 > samples * CLOCK:
            counts["beyond_recording"] += 1
        elif quiet < SILENCE:
            counts["ongoing_self"] += 1
        elif not recent:
            counts["no_recent_partner"] += 1
        else:
            first, last = w.span
            if not (
                first >= 1
                and (first - 1) * FRAME >= w.start
                and last * FRAME <= w.end
                and 0 < last - first <= 64
                and (last - first) % 4 == 0
            ):
                raise ValueError("Target frames would cross the word")
            counts["eligible"] += 1
            counts["ticks"] += (last - first) // 4
            counts["feedback" if w.text in FEEDBACK else "starter"] += 1
            yield index, w


def frame_path(meeting):
    return SCENES / "causal" / (meeting + ".npy")


def frame_offset(source, n):
    if source.read(8) != b"\x93NUMPY\x01\x00":
        raise ValueError("Invalid causal array")
    size = struct.unpack("<H", source.read(2))[0]
    header = ast.literal_eval(source.read(size).decode("latin1"))
    if header != {"descr": "<f2", "fortran_order": False, "shape": (n * 4, 42)}:
        raise ValueError("Wrong causal layout")
    return source.tell()


def window(row, word):
    start, end = word.span
    return {
        "meeting": row["meeting"],
        "split": row["part"],
        "id": word.opaque,
        "start_frame": start,
        "end_frame": end,
    }


def ordered():
    return sorted(entries(), key=lambda row: (PARTS.index(row["part"]), row["meeting"]))


def index():
    tmp = CACHE / "windows.partial"
    counts = defaultdict(Counter)
    people = defaultdict(set)
    teams = defaultdict(set)
    sizes = defaultdict(Counter)
    seen = set()
    with tmp.open("w") as out, ZipFile(ARCHIVE) as source:
        for row in ordered():
            part = row["part"]
            people[part].update(row["speakers"].values())
            teams[part].add(row["team"])
            fields = counts[part]
            fields["recordings"] += 1
            path = frame_path(row["meeting"])
            with path.open("rb") as data:
                offset = frame_offset(data, row["ticks"])
                if path.stat().st_size != offset + row["ticks"] * 4 * 42 * 2:
                    raise ValueError("Incomplete source frame cache")
            items = words(source, row, fields)
            for _, w in candidates(items, row["samples"], fields):
                if w.key in seen:
                    raise ValueError("Repeated word identity")
                seen.add(w.key)
                a, b = w.span
                sizes[part][(b - a) // 4] += 1
                out.write(line(window(row, w)))
    for part, group in counts.items():
        group["speakers"] = len(people[part])
        group["teams"] = len(teams[part])
        if group["in_vocabulary"] != sum(
            group[k]
            for k in (
                "duration_excluded",
                "beyond_recording",
                "ongoing_self",
                "no_recent_partner",
                "eligible",
            )
        ):
            raise ValueError("Incomplete admission accounting")
    if INDEX.exists() and digest(tmp) != digest(INDEX):
        raise ValueError("Refusing to replace the extraction manifest")
    if not INDEX.exists():
        tmp.replace(INDEX)
    else:
        tmp.unlink()
    result = {
        "counts": dict(counts),
        "tick_counts": dict(sizes),
        "teams": {k: sorted(v) for k, v in teams.items()},
        "inputs": {str(p.relative_to(ROOT)): h for p, h in PINS.items()},
        "windows_sha256": digest(INDEX),
        "windows": len(seen),
        "ticks": sum(c["ticks"] for c in counts.values()),
        "input_layout": "data/conversation/ami_scenario/causal/{meeting}.npy",
        "input_dtype": "float16",
        "input_width": 42,
        "frame_ms": 20,
        "tick_frames": 4,
        "encoder_width": 320,
        "output_dtype": "float16",
        "held_overlap_with_listed_ami_ssl_speakers": 0,
    }
    save(INVENTORY, result)
    print(json.dumps(result))


def run(stage):
    if stage == "index":
        index()
    elif stage == "inventory":
        from reasoning_floor_labels import inventory

        inventory()
    else:
        raise ValueError("Unknown metadata stage")
