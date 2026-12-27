import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from xml.etree import ElementTree

from reasoning_floor_data import NAME, micros
from reasoning_gap_data import CLOCK, HORIZON, require
from reasoning_gap_trigger import FIRST

ID = re.compile(r"id\(([^)]+)\)")
CONTENT = range(4, 14)
SUPPORT = 320_000
CONTEXT = 160_000
HOLD = 1_200_000


@dataclass(frozen=True, slots=True)
class Word:
    start: int
    end: int
    speaker: str
    act: str
    code: int


@dataclass(frozen=True, slots=True)
class Gap:
    start: int
    end: int
    role: str
    same_act: bool

    @property
    def length(self):
        return self.end - self.start


def words(archive, row):
    for speaker in row.channels:
        key = f"{row.meeting}.{speaker}"
        tokens = ElementTree.fromstring(archive.read(f"words/{key}.words.xml"))
        acts = ElementTree.fromstring(
            archive.read(f"dialogueActs/{key}.dialog-act.xml")
        )
        indices = {t.attrib[NAME]: i for i, t in enumerate(tokens)}
        require(len(indices) == len(tokens), "Repeated token id")
        labels = defaultdict(set)
        for act in acts:
            codes = [
                code
                for el in act
                if el.get("role") == "da-aspect"
                for code in ID.findall(el.get("href", ""))
            ]
            if len(codes) != 1 or not re.fullmatch(r"ami_da_\d+", codes[0]):
                continue
            label = act.attrib[NAME], int(codes[0].split("_")[-1])
            for node in act:
                if node.tag.endswith("child"):
                    ids = ID.findall(node.get("href", ""))
                    first, last = indices[ids[0]], indices[ids[-1]]
                    require(first <= last and len(ids) <= 2, "Invalid dialogue act")
                    for i in range(first, last + 1):
                        labels[i].add(label)
        for i, node in enumerate(tokens):
            if node.tag != "w" or node.get("punc") == "true":
                continue
            start = micros(node.get("starttime"))
            end = min(row.length, micros(node.get("endtime")))
            if 0 <= start < end:
                typed = labels.get(i, ())
                act, code = next(iter(typed)) if len(typed) == 1 else ("", 0)
                yield Word(start, end, speaker, act, code)


def boundary(tokens):
    speakers = {w.speaker for w in tokens}
    if len(speakers) != 1:
        return "", "", 0
    labels = {(w.act, w.code) for w in tokens}
    act, code = next(iter(labels)) if len(labels) == 1 else ("", 0)
    return tokens[0].speaker, act, code


def span_gap(start, end, left, right, spans):
    a, act, previous = boundary(left)
    b, incoming, following = boundary(right)
    if not a or not b:
        return Gap(start, end, "other", False)
    if a == b:
        return Gap(start, end, "resume", bool(act and act == incoming))
    if following == 1:
        return Gap(start, end, "backchannel", False)
    content = previous in CONTENT and following in CONTENT
    for speaker, (on, off) in spans.items():
        if speaker != a and bisect_left(on, start) > bisect_right(off, start - CONTEXT):
            content = False
        if speaker != b and bisect_left(on, end + CONTEXT) > bisect_right(off, end):
            content = False
    return Gap(start, end, "handover" if content else "other", False)


@dataclass
class Reference:
    start: int
    end: int
    gaps: list
    origins: list
    limit: int

    @classmethod
    def build(cls, stream, limit):
        onsets, offsets, spans = defaultdict(list), defaultdict(list), {}
        merged = []
        for word in sorted(stream, key=lambda w: w.start):
            onsets[word.start].append(word)
            offsets[word.end].append(word)
            on, off = spans.setdefault(word.speaker, ([], []))
            on.append(word.start)
            off.append(word.end)
            if merged and word.start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], word.end)
            else:
                merged.append([word.start, word.end])
        for _, off in spans.values():
            off.sort()
        gaps = [
            span_gap(a, b, offsets[a], onsets[b], spans)
            for (_, a), (b, _) in pairwise(merged)
        ]
        require(gaps, "Missing annotated gaps")
        return cls(merged[0][0], merged[-1][1], gaps, [g.start for g in gaps], limit)

    def locate(self, time):
        j = bisect_right(self.origins, time) - 1
        return j if j >= 0 and time < self.gaps[j].end else None

    def label(self, frame):
        t = frame * CLOCK
        index = self.locate(t)
        if index is None:
            return "speech" if self.start <= t < self.end else "edge"
        return self.gaps[index].role

    def coverage(self, stops):
        found = set()
        for stop in stops:
            index = self.locate((stop + FIRST) * CLOCK)
            if index is not None:
                found.add(index)
        return Counter(
            "trigger" if j in found else "no_trigger"
            for j, gap in enumerate(self.gaps)
            if gap.role == "handover"
        )

    def score(self, releases):
        counts = Counter()
        responses, any_in_gap = {}, {}
        terminal = None
        for stop, tick in releases:
            t = tick * CLOCK
            counts["sent"] += 1
            j = self.locate(t)
            if j is None:
                counts[self.label(tick)] += 1
                counts["harm"] += 1
                if t >= self.end and terminal is None:
                    terminal = t - self.end
                continue
            gap = self.gaps[j]
            elapsed = t - gap.start
            duplicate = j in any_in_gap
            any_in_gap.setdefault(j, elapsed)
            supported = abs(stop * CLOCK - gap.start) <= SUPPORT
            valid = not duplicate and supported
            hold = gap.role == "resume" and gap.length <= HOLD
            counts["hold"] += int(hold)
            counts["hold_same_act"] += int(hold and gap.same_act)
            counts["backchannel"] += int(gap.role == "backchannel")
            counts["harm"] += int(hold or not valid)
            counts["unsupported"] += int(not supported)
            counts["duplicate"] += int(duplicate)
            if valid and gap.role == "handover":
                responses[j] = elapsed
                counts["gain_us"] += max(0, HORIZON - elapsed)
                counts["handover_hits"] += 1
        return counts, {
            "handover": [
                responses.get(i)
                for i, g in enumerate(self.gaps)
                if g.role == "handover"
            ],
            "idle_1600": [
                any_in_gap.get(i)
                for i, g in enumerate(self.gaps)
                if g.length >= HORIZON
            ],
            "idle_3040": [
                any_in_gap.get(i)
                for i, g in enumerate(self.gaps)
                if g.length >= 3_040_000
            ],
            "terminal_1600": [terminal] if self.limit - self.end >= HORIZON else [],
        }
