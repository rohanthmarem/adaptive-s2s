from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from xml.etree import ElementTree
from zipfile import ZipFile

from reasoning_floor_data import (
    ARCHIVE,
    EXPERIMENT,
    FEEDBACK,
    INDEX,
    INVENTORY,
    NAME,
    STARTERS,
    candidates,
    digest,
    ordered,
    save,
    words,
)

ACTIONS = ("passive", "wait", "acknowledge", "defer")
ROLE = {1: 0, 2: 1, 3: 1, 9: 2}
REFERENCE = re.compile(r"id\(([^)]+)\)")


@dataclass(frozen=True, slots=True)
class Label:
    code: int
    act: str
    linked: bool

    @property
    def role(self):
        return ROLE.get(self.code, 3)

    @property
    def question(self):
        return self.code in (5, 8, 11, 13)


def reference(node):
    return REFERENCE.findall(node.get("href", ""))


def target_acts(archive, meeting):
    pairs = ElementTree.fromstring(
        archive.read(f"dialogueActs/{meeting}.adjacency-pairs.xml")
    )
    result = set()
    for pair in pairs:
        targets = [
            ref for el in pair if el.get("role") == "target" for ref in reference(el)
        ]
        sources = [
            ref for el in pair if el.get("role") == "source" for ref in reference(el)
        ]
        for target in targets:
            if any(
                target.split(".")[:2] != source.split(".")[:2] for source in sources
            ):
                result.add(target)
    return result


def linked_words(nodes, acts, linked):
    ids = [el.get(NAME) for el in nodes]
    positions = {key: i for i, key in enumerate(ids)}
    if len(positions) != len(ids) or None in positions:
        raise ValueError("Missing or repeated AMI word reference")
    for act in acts:
        kinds = [
            key
            for node in act
            if node.get("role") == "da-aspect"
            for key in reference(node)
        ]
        if len(kinds) != 1 or not re.fullmatch(r"ami_da_[0-9]+", kinds[0]):
            continue
        key = act.attrib[NAME]
        label = Label(int(kinds[0].split("_")[-1]), key, key in linked)
        for node in act:
            if not node.tag.endswith("child"):
                continue
            refs = reference(node)
            if not 1 <= len(refs) <= 2 or any(ref not in positions for ref in refs):
                raise ValueError("Unresolved act reference")
            a, b = positions[refs[0]], positions[refs[-1]]
            if b < a:
                raise ValueError("Backwards act reference")
            for word in ids[a : b + 1]:
                yield word, label


def labels(archive, row, *, released=False):
    if row["split"] not in ("train", "validation") or (
        row["part"] != "fit" and not released
    ):
        raise ValueError("Unreleased role labels")
    meeting = row["meeting"]
    linked = target_acts(archive, meeting)
    result = {}
    for channel in row["speakers"]:
        prefix = f"{meeting}.{channel}"
        nodes = ElementTree.fromstring(archive.read(f"words/{prefix}.words.xml"))
        acts = ElementTree.fromstring(
            archive.read(f"dialogueActs/{prefix}.dialog-act.xml")
        )
        for key, value in linked_words(nodes, acts, linked):
            if result.setdefault(key, value) != value:
                result[key] = Label(-1, "", False)
    return result


def consequences(items, index):
    w = items[index]
    self_quiet = True
    partner_spoke = False
    through = False
    for k in range(index + 1, len(items)):
        other = items[k]
        if other.start >= w.end + 1_200_000:
            break
        if not other.text:
            continue
        if other.speaker != w.speaker:
            partner_spoke |= other.end > w.end
        else:
            if other.start < w.end + 160_000:
                self_quiet = False
            if other.text not in FEEDBACK and other.text not in STARTERS:
                through = True
    return self_quiet, through, partner_spoke


def inventory():
    index = json.loads(INVENTORY.read_text())
    if digest(INDEX) != index["windows_sha256"]:
        raise ValueError("Extraction membership changed")
    counts = defaultdict(Counter)
    tokens = defaultdict(Counter)
    codes = Counter()
    duration = defaultdict(Counter)
    seen = 0
    with ZipFile(ARCHIVE) as archive, INDEX.open() as windows:
        for row in ordered():
            if row["part"] != "fit":
                break
            items = words(archive, row, Counter())
            acts = labels(archive, row)
            for i, w in candidates(items, row["samples"], Counter()):
                if json.loads(next(windows))["id"] != w.opaque:
                    raise ValueError("Wrong speaker or window ordering")
                event = acts.get(w.key, Label(0, "", False))
                role = ACTIONS[event.role]
                codes[event.code] += 1
                tokens[w.text][role] += 1
                quiet, through, _ = consequences(items, i)
                counts["all"][role] += 1
                counts["feedback" if w.text in FEEDBACK else "starter"][role] += 1
                if event.linked:
                    counts["linked_target"][role] += 1
                if quiet:
                    counts["quiet160"][role] += 1
                if through:
                    counts["further_content1200"][role] += 1
                a, b = w.span
                duration[(b - a) // 4][role] += 1
                seen += 1
    if seen != index["counts"]["fit"]["eligible"]:
        raise ValueError("Incomplete fitting labels")
    result = {
        "part": "fit",
        "seen": seen,
        "roles": dict(counts),
        "code_counts": dict(codes),
        "word_counts": dict(tokens),
        "ticks": dict(duration),
    }
    save(EXPERIMENT / "reasoning_floor_fit_counts.json", result)
    print(result["seen"], result["roles"], result["code_counts"])
