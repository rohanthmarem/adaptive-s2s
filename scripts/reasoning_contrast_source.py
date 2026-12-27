from __future__ import annotations

import bisect
import csv
import json
import re
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from xml.etree import ElementTree

from scripts.reasoning_floor_data import (
    ARCHIVE,
    CLOCK,
    EXPERIMENT,
    FRAME,
    NAME,
    PINS,
    ROOT,
    SCENES,
    digest,
    line,
    micros,
    save,
    sha,
)

CACHE = ROOT / "out/reasoning_contrast"
TRIALS = CACHE / "trials.tsv"
TRIALS_URL = "https://raw.githubusercontent.com/prosodylab/prosodylabDatasets/ea1faac69ab97c17a081031e8a233e81baeec357/data/trueAlternatives.txt"
TRIALS_HASH = "bdcb357a2126e57d99bfd08ae99dca46f5d37733eb6f1f77fa4ac0d61e5cbb36"
CONDITIONS = {"Alternative", "NoAlternative", "New"}
PRIOR = EXPERIMENT / "reasoning_floor_time_inventory.json"
SCENARIO = SCENES / "manifest.json"
TEAMS = {"team_05": "fit", "team_20": "test", "team_28": "test", "team_29": "test"}
INVENTORY = EXPERIMENT / "contrast_inventory.json"
INPUTS = CACHE / "targets.jsonl"
SECRET = CACHE / "conditions.json"
TRAIN = CACHE / "fit_targets.json"
LEXICAL = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
TICK = 4


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    if not TRIALS.exists():
        with urllib.request.urlopen(TRIALS_URL, timeout=8) as source:
            data = source.read(145000)
        if sha(data.decode()) != TRIALS_HASH:
            raise ValueError("Unexpected ProsodyLab trial bytes")
        with TRIALS.open("xb") as output:
            output.write(data)
    if digest(TRIALS) != TRIALS_HASH:
        raise ValueError("Changed local trial data")


def target(text):
    phrase = re.split(r"\s+(?:an?|some|the)\s+", " " + text, flags=re.IGNORECASE)[-1]
    tokens = tuple(phrase.strip().rstrip("!.").split())
    if len(tokens) < 2 or not all(map(LEXICAL.fullmatch, tokens)):
        raise ValueError("Invalid adjective and head")
    return tokens


def partition(speaker, tokens, seen_speakers, seen_heads):
    return {
        (True, True): "fit",
        (True, False): "new_item",
        (False, True): "new_speaker",
        (False, False): "test",
    }[speaker in seen_speakers, tokens[-1].casefold() in seen_heads]


def trial_id(row):
    return sha(
        "context/observation/"
        + row["participant"]
        + "/"
        + row["item"]
        + "/"
        + row["trial"]
    )


def hide_context(rows):
    speakers = {v["participant"] for v in rows}
    heads = {target(v["text"])[-1].casefold() for v in rows}
    seen = set(sorted(speakers, key=lambda s: sha("context/speaker/" + s))[:7])
    seen_heads = set(sorted(heads, key=lambda s: sha("context/target/" + s))[:5])
    groups = defaultdict(list)
    for row in rows:
        groups[row["participant"], row["item"]].append(row)
    skipped = Counter()
    labels, payload = {}, []
    for (speaker, item), group in sorted(groups.items()):
        contexts = {row["context"] for row in group}
        if not contexts <= CONDITIONS or len(contexts) != len(group):
            raise ValueError("Unknown or duplicate context")
        if contexts != CONDITIONS:
            skipped["incomplete"] += len(group)
            continue
        phrases = {target(row["text"]) for row in group}
        if len(phrases) != 1:
            skipped["unequal_target"] += len(group)
            continue
        phrase = phrases.pop()
        part = partition(speaker, phrase, seen, seen_heads)
        for row in group:
            key = trial_id(row)
            if key in labels:
                raise ValueError("Duplicate trial")
            labels[key] = [speaker, item, row["context"]]
            pitch = None if row["rpitch"] == "NA" else float(row["rpitch"])
            payload.append(
                {
                    "id": key,
                    "part": part,
                    "phrase": phrase,
                    "pitch": pitch,
                    "intensity": float(row["rintensity"]),
                    "duration": float(row["rduration"]),
                }
            )
    return sorted(payload, key=lambda v: v["id"]), labels, skipped


def write_inputs():
    fetch()
    with TRIALS.open(newline="") as f:
        trials = list(csv.DictReader(f, delimiter="\t"))
    payload, labels, skipped = hide_context(trials)
    encoded = "".join(map(line, payload))
    if INPUTS.exists() and digest(INPUTS) != sha(encoded):
        raise ValueError("Sealed inputs have changed")
    if not INPUTS.exists():
        with INPUTS.open("x") as stream:
            stream.write(encoded)
    save(SECRET, labels)
    save(TRAIN, {v["id"]: labels[v["id"]][2] for v in payload if v["part"] == "fit"})
    return {
        "rows": len(trials),
        "three_conditions": len(payload) // 3,
        "excluded_rows": dict(skipped),
        "partition_rows": dict(Counter(v["part"] for v in payload)),
        "pitch_missing": sum(v["pitch"] is None for v in payload),
        "payload": digest(INPUTS),
        "answers": digest(SECRET),
        "data": digest(TRIALS),
    }


def meetings():
    for path in (ARCHIVE, SCENARIO):
        if digest(path) != PINS[path]:
            raise ValueError(f"AMI source drift in {path.name}")
    past = json.loads(PRIOR.read_text())["partitions"]
    allowed = set(past["fit"]["groups"] + past["calibrate"]["groups"])
    if set(TEAMS) - allowed:
        raise ValueError("Previously held team")
    selected = []
    people = {}
    for v in json.loads(SCENARIO.read_text()):
        team = v["team"]
        if team not in TEAMS:
            continue
        if v["split"] != "train" or v["has_disfluency"] is not True:
            raise ValueError("Only annotated training meetings")
        selected.append(v | {"part": TEAMS[team]})
        for speaker in v["speakers"].values():
            if people.setdefault(speaker, team) != team:
                raise ValueError("Speaker crosses teams")
    if len(people) != 16 or Counter(r["team"] for r in selected) != Counter(
        dict.fromkeys(TEAMS, 4)
    ):
        raise ValueError("Unexpected AMI population")
    return sorted(selected, key=lambda v: v["meeting"])


@dataclass(frozen=True, slots=True)
class Word:
    key: str
    text: str
    start: int
    end: int
    full: bool

    @property
    def first(self):
        return (self.start + self.end) // (2 * FRAME) - 1

    @property
    def width(self):
        return self.end - self.start

    @property
    def ready(self):
        return (
            self.full and self.start >= 8 * FRAME and 6 * FRAME <= self.width <= CLOCK
        )

    def block(self, shift=0):
        start = self.first + shift
        if (
            not self.ready
            or (start - 1) * FRAME < self.start
            or (start + TICK) * FRAME > self.end
        ):
            raise ValueError("Frame support crosses a lexical boundary")
        return slice(start, start + TICK)

    def recorded(self, meeting):
        return self.end <= min(
            meeting["ticks"] * TICK * FRAME, meeting["samples"] * CLOCK // 16000
        )


def stream_name(meeting, role):
    return meeting["meeting"] + "." + role


def read_words(archive, stream):
    root = ElementTree.fromstring(archive.read(f"words/{stream}.words.xml"))
    words, positions, audible = [], {}, []
    for idx, tag in enumerate(root):
        positions[tag.get(NAME)] = idx
        start, end = micros(tag.get("starttime")), micros(tag.get("endtime"))
        if tag.tag not in ("w", "vocalsound") or tag.get("punc") == "true":
            words.append(None)
            continue
        if 0 <= start < end:
            audible.append((start, end))
        token = tag.text or ""
        full = (
            not tag.get("trunc")
            and not tag.get("mispronounced")
            and bool(LEXICAL.fullmatch(token))
        )
        words.append(
            Word(tag.get(NAME), token, start, end, full) if tag.tag == "w" else None
        )
    return words, positions, audible


def occupancy(spans):
    spans = list(spans)
    return sorted(a for a, _ in spans), sorted(b for _, b in spans)


def collides(word, other):
    starts, ends = other
    return bisect.bisect_left(starts, word.end) > bisect.bisect_right(ends, word.start)


def conversation(archive, meeting):
    streams = {
        role: read_words(archive, stream_name(meeting, role))
        for role in sorted(meeting["speakers"])
    }
    for role, (words, positions, _) in streams.items():
        others = occupancy(
            span
            for r, (_, _, intervals) in streams.items()
            if r != role
            for span in intervals
        )
        yield role, words, positions, others


def marked_type(node):
    ptr = next((c for c in node if c.get("role") == "dsfl-type"), None)
    if ptr is None:
        raise ValueError("Disfluency has no type")
    return int(re.fullmatch(r"dsfl-types.xml#id\(ami_dsfl_(\d+)\)", ptr.get("href"))[1])


def child_indices(node, words, positions):
    found = set()
    for child in node.iter():
        if not child.tag.endswith("}child"):
            continue
        keys = re.findall(r"id\(([^()]+)\)", child.get("href"))
        if not 1 <= len(keys) <= 2:
            raise ValueError("Invalid word reference")
        a, b = positions[keys[0]], positions[keys[-1]]
        if a > b:
            raise ValueError("Backwards word reference")
        found.update(i for i in range(a, b + 1) if words[i] is not None)
    return sorted(found)


@dataclass(frozen=True, slots=True)
class Revision:
    target: int
    stable: int | None
    exact: bool


def replacement(old, new, words):
    if (
        not old
        or not new
        or max(old) >= min(new)
        or not all(words[i].full for i in old + new)
    ):
        return None
    before = [words[i].text.casefold() for i in old]
    after = [words[i].text.casefold() for i in new]
    fresh = [i for i, v in enumerate(after) if v not in before]
    if len(fresh) != 1 or not set(before).difference(after):
        return None
    j = fresh[0]
    exact = (
        len(before) == len(after) and sum(a != b for a, b in zip(before, after)) == 1
    )
    adjacent = [
        i
        for i in (j - 1, j + 1)
        if 0 <= i < len(after) and before.count(after[i]) == after.count(after[i]) == 1
    ]
    k = min(adjacent, key=lambda i: sha(words[new[i]].key), default=None)
    return Revision(new[j], new[k] if k is not None else None, exact)


def annotations(archive, stream, words, positions, counts):
    root = ElementTree.fromstring(archive.read(f"disfluency/{stream}.disfluency.xml"))
    blocked = set(child_indices(root, words, positions))
    revisions, repeats = [], set()
    for event in root.iter("dsfl"):
        kind = marked_type(event)
        if kind not in (12, 13):
            continue
        name = "repeat" if kind == 12 else "replace"
        counts[name] += 1
        nested = [x for x in event if x.tag == "dsfl"]
        old, new = ([c for c in nested if marked_type(c) == v] for v in (19, 18))
        if len(old) != 1 or len(new) != 1:
            counts[name + "_complex"] += 1
            continue
        links = [c.get("href") for c in new[0] if c.get("role") == "rm-ref"]
        if links and links != [f"{stream}.disfluency.xml#id({old[0].get(NAME)})"]:
            counts[name + "_bad_link"] += 1
            continue
        first, second = [child_indices(c[0], words, positions) for c in (old, new)]
        if kind == 12:
            if (
                first
                and second
                and max(first) < min(second)
                and [words[i].text.casefold() for i in first]
                == [words[i].text.casefold() for i in second]
            ):
                repeats.update(second)
            continue
        revision = replacement(first, second, words)
        if revision is None:
            counts["replace_unresolved"] += 1
        else:
            revisions.append(revision)
    collisions = Counter(r.target for r in revisions)
    safe = [
        r for r in revisions if collisions[r.target] == 1 and r.target not in repeats
    ]
    counts["replace_ambiguous"] += len(revisions) - len(safe)
    return blocked, safe, repeats
