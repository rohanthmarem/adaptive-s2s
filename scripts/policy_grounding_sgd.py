from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import httpx

from inkling_duplex.llm import Turn

DATA = Path("out/policy/grounding/sgd")
PROTOCOL = Path("experiments/policy/grounding_sgd_protocol.json")
TRANSFER = Path("experiments/policy/grounding_transfer_protocol.json")
SOURCE = "https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue"


@dataclass(frozen=True)
class Request:
    key: str
    service: str
    slot: str
    temporal: bool
    text: str
    history: tuple[Turn, ...]
    supplied: str

    def prior(self, supplied: bool) -> tuple[Turn, ...]:
        if not supplied:
            return self.history
        if not self.history:
            return (Turn("assistant", self.supplied),)
        if self.history[-1].role != "assistant":
            raise ValueError("Missing previous assistant turn")
        return (*self.history[:-1], Turn("assistant", self.history[-1].text + " " + self.supplied))


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def files(split, source, fetch=False):
    revision = source["revision"]
    if not re.fullmatch("[0-9a-f]{40}", revision) or split not in ("dev", "test", "train"):
        raise ValueError("Invalid release")
    n, expected = source["split_files"][split]
    paths = [DATA / split / f"dialogues_{i:03}.json" for i in range(1, n + 1)]
    if fetch:
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(timeout=15, trust_env=False) as client:
            for path in paths:
                if path.exists():
                    continue
                raw = client.get(f"{SOURCE}/{revision}/{split}/{path.name}").raise_for_status().content
                tmp = path.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(path)
    release = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Use --fetch for the pinned public release. Missing {path}")
        raw = path.read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        release.update(blob.encode())
    if release.hexdigest() != expected:
        raise ValueError("Changed public dialogue files")
    return paths


def actions(turn):
    return [(frame["service"], a) for frame in turn["frames"] for a in frame["actions"]]


def single_request(turn):
    if len(turn["frames"]) != 1:
        return None
    frame = turn["frames"][0]
    if len(frame["actions"]) != 1:
        return None
    action = frame["actions"][0]
    if action["act"] != "REQUEST" or frame["state"]["requested_slots"] != [action["slot"]]:
        return None
    return frame["service"], action["slot"]


def inform(next_turn, service, slot):
    matches = [
        a for s, a in actions(next_turn) if s == service and a["slot"] == slot and a["act"] == "INFORM"
    ]
    if len(matches) != 1:
        return None
    match = matches[0]
    if len(match["canonical_values"]) != 1 or len(match["values"]) != 1:
        return None
    spans = [
        next_turn["utterance"][s["start"] : s["exclusive_end"]]
        for frame in next_turn["frames"]
        if frame["service"] == service
        for s in frame["slots"]
        if s["slot"] == slot
    ]
    if len(spans) != 1 or normalize(spans[0]) != normalize(match["values"][0]):
        return None
    return normalize(spans[0]), normalize(match["canonical_values"][0])


def requests(dialogue, slots, stats):
    history = []
    heard = set()
    turns = dialogue["turns"]
    for i, turn in enumerate(turns):
        text = turn["utterance"]
        if turn["speaker"] != ("USER" if i % 2 == 0 else "SYSTEM"):
            raise ValueError("Non-alternating dialogue roles")
        if i % 2 == 0 and i + 1 < len(turns) and (target := single_request(turn)):
            service, slot = target
            category = service.split("_", 1)[0]
            temporal = slot in slots.get(category, ())
            result = inform(turns[i + 1], service, slot)
            memory = " " + normalize(" ".join(t.text for t in history) + " " + text) + " "
            if not result or not all(result):
                key = "missing_or_ambiguous_span"
            elif target in heard:
                key = "earlier_slot"
            elif any(f" {value} " in memory for value in result):
                key = "earlier_value"
            else:
                key = "selected"
                yield Request(
                    f"{dialogue['dialogue_id']}/{i}",
                    service,
                    slot,
                    temporal,
                    text,
                    tuple(history),
                    turns[i + 1]["utterance"],
                )
            stats["time" if temporal else "other"][key] += 1
        heard.update((s, a["slot"]) for s, a in actions(turn) if a["values"])
        heard.update((f["service"], slot["slot"]) for f in turn["frames"] for slot in f["slots"])
        history.append(Turn("user" if i % 2 == 0 else "assistant", text))


def collect(split, fetch=False):
    protocol = json.loads(PROTOCOL.read_text())
    if split == "train":
        protocol["source"]["split_files"][split] = json.loads(TRANSFER.read_text())["split_files"]
    stats = {"time": Counter(), "other": Counter()}
    slots = protocol["design"]["temporal_slots"]
    selected, meetings = [], set()
    for path in files(split, protocol["source"], fetch):
        for dialogue in json.loads(path.read_bytes()):
            name = dialogue["dialogue_id"]
            if name in meetings:
                raise ValueError("Repeated dialogue")
            meetings.add(name)
            selected.extend(requests(dialogue, slots, stats))
    if len({r.key for r in selected}) != len(selected):
        raise ValueError("Duplicate request")
    return selected, {"dialogues": len(meetings), **stats}
