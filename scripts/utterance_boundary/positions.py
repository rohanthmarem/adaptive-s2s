from __future__ import annotations

import copy
import re
from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate

from adaptive_s2s.textutil import tokens
from inkling_duplex.phrases import speakable
from scripts.utterance_boundary.candidate import sentences
from scripts.utterance_boundary.controls import SYSTEMS
from scripts.utterance_boundary.replay import GAP, chunks

END = re.compile(r"""[.?!…]+["')\]}»]*(?= |$)""")
CLASSES = {
    "degree": r"(?:ph\.?d|m\.?sc|b\.?sc|m\.?a|b\.?a|m\.?d)\.",
    "title": r"(?:ms|mr|mrs|dr|prof|capt|rev|lt|gov|rep|sen|gen|sr|jr|col)\.",
    "initial": r"[a-z]\.",
    "acronym": r"(?:[a-z]\.){2,}",
    "measure": r"(?:\d+(?:\.\d+)?\s*)?(?:[ckm]?m|kg|lbs?|in|ft|oz|[km]l|°[fc]|min|sec|hr|mph)\.?",
    "numeral": r".*\d(?:[\d.,:%°]+)?",
    "clock": r"[ap]\.m\.",
}
SUFFIX = {tag: re.compile(pattern, re.I) for tag, pattern in CLASSES.items()}


@dataclass(frozen=True, slots=True)
class Site:
    offset: int
    character: int
    kind: str
    tags: tuple[str, ...]


def tags(prefix):
    if not prefix:
        return ()
    tail = prefix.split()[-1]
    bare = tail.rstrip("\"')]}»")
    labels = []
    if tail.endswith(("'", '"', "»")):
        labels.append("closed_quote")
    if bare.endswith("?"):
        labels.append("question")
    if bare.endswith("!"):
        labels.append("exclamation")
    clean = bare.lstrip("\"'([{«").rstrip("?!")
    labels.extend(key for key, rule in SUFFIX.items() if rule.fullmatch(clean))
    return tuple(labels)


def sites(passage):
    raw = passage.text
    text = speakable(raw)
    hard = {m.end() for m in END.finditer(text)}
    marked = set()
    indexed = []
    cursor = 0
    for i, gap in enumerate(passage.separators):
        part = passage.parts[i]
        cursor += len(part)
        offset = len(speakable(raw[:cursor]))
        marked.add(offset)
        if tokens(speakable(part)) and tokens(speakable(passage.parts[i + 1])):
            kind = "unspaced" if not gap else "terminal" if offset in hard else "unmarked"
            groups = list(tags(text[:offset]))
            if len(passage.parts) >= 3:
                groups.append("multi")
            if len(speakable(part).split()) == 1:
                groups.append("one_word")
            if passage.speakers and passage.speakers[i] and passage.speakers[i] == passage.speakers[i + 1]:
                groups.append("same_speaker")
            indexed.append(Site(offset, cursor + 1, kind, tuple(groups)))
        cursor += len(gap)
    for offset in sorted(hard - marked - {len(text)}):
        indexed.append(Site(offset, 0, "internal", tags(text[:offset])))
    return tuple(indexed), marked


@dataclass(frozen=True, slots=True)
class Delivery:
    edges: dict[int, int]
    ends: tuple[int, ...]
    events: tuple[int, ...]
    silence: tuple[int, ...]
    changed_text: bool
    changed_words: bool

    def available(self, offset, eos):
        i = bisect_left(self.ends, offset)
        return self.events[i] if i < len(self.ends) else eos


def outputs(segments, text, shared=None):
    position = 0
    ends, events, pauses, parts = [], [], [], []
    for phrase, step in segments:
        if shared is None:
            split = [phrase]
        elif shared:
            split = list(sentences(phrase, GAP))
        else:
            split = GAP.split(phrase.strip())
        if " ".join(split) != phrase:
            raise ValueError("Cannot align inputs to the renderer")
        started = False
        for piece in split:
            position += len(piece)
            if shared is None or tokens(piece):
                if started:
                    pauses.append(ends[-1])
                started = True
                parts.append(piece)
                ends.append(position)
                events.append(step)
            position += 1
    sent = " ".join(parts)
    cuts = dict(zip(ends[:-1], events[:-1], strict=True))
    return Delivery(cuts, tuple(ends), tuple(events), tuple(pauses), sent != text, tokens(sent) != tokens(text))


def tail_status(splitter, segments, whitespace):
    stream = copy.copy(splitter)
    ready = [phrase for phrase, _ in segments]
    if whitespace:
        ready.extend(stream.feed(" "))
    before = stream.buffer, stream.emitted
    guess = stream.preview()
    if (stream.buffer, stream.emitted) != before:
        raise ValueError("Preview changed the stream")
    rest = stream.flush()
    if stream.flush() or stream.preview() is not None or stream.buffer:
        raise ValueError("Second flush was not empty")
    if not any(tokens(p) for p in rest):
        return "confirmed", False
    return ("preview" if rest == [guess] else "held"), not any(tokens(p) for p in ready)


def feed(factory, pieces, cap, tail):
    instance = factory(first_max_words=cap)
    segments = [(phrase, k) for k, p in enumerate(pieces, 1) for phrase in instance.feed(p)]
    final = {suffix: tail_status(instance, segments, suffix == "space") for suffix in ("bare", "space")} if tail else {}
    segments.extend((phrase, len(pieces) + 1) for phrase in instance.flush())
    return segments, final


def compare(passage, mode, cap):
    pieces = chunks(passage.text, mode)
    if "".join(pieces) != passage.text:
        raise ValueError("Chunking lost text")
    expected = speakable(passage.text)
    clocks = tuple(accumulate(map(len, pieces)))
    paths, finals = {}, {}
    for name in ("current", "candidate", "end_only"):
        segments, final = feed(SYSTEMS[name], pieces, cap, mode == "pieces" and name != "end_only")
        if final:
            finals[name] = final
        if name != "end_only":
            paths[name] = outputs(segments, expected)
        paths[name + "_legacy"] = outputs(segments, expected, False)
        paths[name + "_shared"] = outputs(segments, expected, True)
    return clocks, paths, finals


def reference_step(site, clocks):
    return bisect_left(clocks, site.character) + 1
