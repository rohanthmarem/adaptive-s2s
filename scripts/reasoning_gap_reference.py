import re
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np
from reasoning_floor_data import NAME, micros
from reasoning_gap_data import HORIZON, require

ID = re.compile(r"id\(([^)]+)\)")
CONTENT = frozenset(range(4, 14))
OTHER, RESUME, HANDOVER, BACKCHANNEL = range(4)
ROLES = ("other", "resume", "handover", "backchannel")
NO_ACT = ("", 0)
SIDE = 160_000
SUPPORT = 320_000
HOLD_LIMIT = 1_200_000


@dataclass(frozen=True, slots=True)
class Word:
    start: int
    end: int
    channel: str
    act: str = ""
    code: int = 0
    filler: bool = False


@dataclass(slots=True)
class Intervals:
    start: np.ndarray
    end: np.ndarray

    def lookup(self, values):
        pos = np.searchsorted(self.start, values, side="right")
        index = np.maximum(pos - 1, 0)
        if not len(self.start):
            return index, np.zeros_like(values, dtype=bool)
        return index, (pos > 0) & (values < self.end[index])

    def durations_to(self, times):
        completed = np.searchsorted(self.end, times, side="right")
        total = np.r_[np.int64(0), np.cumsum(self.end - self.start)][completed]
        if not len(self.start):
            return total
        active = np.minimum(len(self.start) - 1, completed)
        return total + np.where(
            completed == len(self.start), 0, np.maximum(0, times - self.start[active])
        )


@dataclass(slots=True)
class Reference:
    gaps: Intervals
    role: np.ndarray
    same_act: np.ndarray
    previous_filler: np.ndarray
    sustained: np.ndarray
    speech: Intervals
    vocal: Intervals
    fillers: Intervals
    audit: Counter

    def cue_target(self, times):
        return (
            self.fillers.durations_to(times)
            - self.fillers.durations_to(times - 480_000)
            >= 80_000
        )


def union(periods):
    starts, ends = [], []
    for start, end in sorted(periods):
        require(start < end, "Empty interval in reference")
        if not ends or start > ends[-1]:
            starts.append(start)
            ends.append(end)
        elif end > ends[-1]:
            ends[-1] = end
    return Intervals(np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64))


def acts(nodes, keys, audit):
    position = {key: i for i, key in enumerate(keys)}
    require(len(position) == len(keys), "Repeated AMI source token")
    mapping = {}
    for node in nodes:
        codes = [
            k
            for el in node
            if el.get("role") == "da-aspect"
            for k in ID.findall(el.get("href", ""))
        ]
        if len(codes) != 1 or not re.fullmatch(r"ami_da_[0-9]+", codes[0]):
            audit["untyped_acts"] += 1
            continue
        label = (node.attrib[NAME], int(codes[0].removeprefix("ami_da_")))
        for child in node:
            if not child.tag.endswith("child"):
                continue
            href = ID.findall(child.get("href", ""))
            require(1 <= len(href) <= 2, "Malformed dialogue act")
            first, last = position[href[0]], position[href[-1]]
            require(first <= last, "Reversed dialogue act")
            for key in keys[first : last + 1]:
                if key in mapping and label != mapping[key]:
                    audit["ambiguous_memberships"] += 1
                    mapping[key] = NO_ACT
                else:
                    mapping[key] = label
    return mapping


def channel(nodes, dialogues, channel_id, length, audit):
    words, vocals = [], []
    keys = [node.attrib[NAME] for node in nodes]
    mapping = acts(dialogues, keys, audit)
    for node, key in zip(nodes, keys, strict=True):
        if node.tag not in ("w", "vocalsound") or node.get("punc") == "true":
            continue
        start, end = micros(node.get("starttime")), micros(node.get("endtime"))
        if end > length:
            audit["clipped_or_outside"] += 1
            end = length
        if not 0 <= start < end:
            audit["omitted_" + node.tag] += 1
            continue
        if node.tag == "vocalsound":
            vocals.append((start, end))
            continue
        act, code = mapping.get(key, NO_ACT)
        if not code:
            audit["words_no_unique_act"] += 1
        filler = (node.text or "").strip().lower() in ("uh", "um")
        words.append(Word(start, end, channel_id, act, code, filler))
    return words, vocals


def boundary(index, key, word):
    previous = index.get(key)
    if previous is None:
        index[key] = word
    else:
        channel_id = word.channel if previous.channel == word.channel else ""
        act, code = (
            (word.act, word.code) if channel_id and word.act == previous.act else NO_ACT
        )
        index[key] = Word(
            word.start, word.end, channel_id, act, code, word.filler and previous.filler
        )


def classify(left, right, spans):
    if not left.channel or not right.channel:
        return OTHER
    if left.channel == right.channel:
        return RESUME
    if right.code == 1:
        return BACKCHANNEL
    if left.code not in CONTENT or right.code not in CONTENT:
        return OTHER
    for speaker, (starts, ends) in spans.items():
        if speaker != left.channel and bisect_left(starts, left.end) > bisect_right(
            ends, left.end - SIDE
        ):
            return OTHER
        if speaker != right.channel and bisect_left(
            starts, right.start + SIDE
        ) > bisect_right(ends, right.start):
            return OTHER
    return HANDOVER


def timeline(words, vocals, audit):
    onsets, offsets = {}, {}
    spans = {}
    for word in words:
        boundary(onsets, word.start, word)
        boundary(offsets, word.end, word)
        starts, ends = spans.setdefault(word.channel, ([], []))
        starts.append(word.start)
        ends.append(word.end)
    for starts, ends in spans.values():
        starts.sort()
        ends.sort()
    speech = union((w.start, w.end) for w in words)
    gaps = Intervals(speech.end[:-1], speech.start[1:])
    role, same_act, previous_filler = [], [], []
    incoming, outgoing = [], []
    for start, end in zip(gaps.start, gaps.end, strict=True):
        left, right = offsets[int(start)], onsets[int(end)]
        event = classify(left, right, spans)
        role.append(event)
        same_act.append(event == RESUME and bool(left.act) and left.act == right.act)
        previous_filler.append(left.filler)
        incoming.append(right.channel)
        outgoing.append(left.channel)
    sustained = np.equal(np.asarray(role), HANDOVER)
    for owner in spans:
        active = union((w.start, w.end) for w in words if w.channel == owner)
        base = active.durations_to(gaps.end)
        amount = active.durations_to(gaps.end + 800_000) - base
        returned = active.durations_to(gaps.end + 480_000) > base
        sustained &= (np.asarray(incoming) != owner) | (amount >= 400_000)
        sustained &= (np.asarray(outgoing) != owner) | ~returned
    audit.update(
        words=len(words),
        vocals=len(vocals),
        fillers=sum(w.filler for w in words),
        gaps=len(role),
        speech_components=len(speech.start),
        speech_us=int((speech.end - speech.start).sum()),
        bounded_gap_us=int((gaps.end - gaps.start).sum()),
    )
    return Reference(
        gaps,
        np.array(role, dtype=np.uint8),
        np.array(same_act, dtype=bool),
        np.array(previous_filler, dtype=bool),
        sustained,
        speech,
        union(vocals),
        union((w.start, w.end) for w in words if w.filler),
        audit,
    )


def reference(archive, row, *, sealed=False):
    require(row.split != "test" or sealed, "No test references before prediction lock")
    words, vocals, counts = [], [], Counter()
    for ch in row.channels:
        prefix = f"{row.meeting}.{ch}"
        tokens = ET.fromstring(archive.read(f"words/{prefix}.words.xml"))
        dialogues = ET.fromstring(archive.read(f"dialogueActs/{prefix}.dialog-act.xml"))
        items, periods = channel(tokens, dialogues, ch, row.length, counts)
        words.extend(items)
        vocals.extend(periods)
    result = timeline(words, vocals, counts)
    require(
        len(result.gaps.start) > 0
        and counts["speech_us"] + counts["bounded_gap_us"]
        == result.speech.end[-1] - result.speech.start[0],
        "Incomplete reference inventory",
    )
    return result


def strata(ref):
    duration = ref.gaps.end - ref.gaps.start
    hold = (ref.role == RESUME) & (duration <= HOLD_LIMIT)
    return {
        "all": np.ones(len(ref.role), bool),
        **{name: ref.role == number for number, name in enumerate(ROLES)},
        "hold": hold,
        "same_act_hold": hold & ref.same_act,
        "after_filler": ref.previous_filler,
        "filler_hold": ref.previous_filler & hold,
        "idle": duration >= HORIZON,
        "sustained": ref.sustained,
    }
