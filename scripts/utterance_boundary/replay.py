from __future__ import annotations

import ast
import copy
import re
from dataclasses import dataclass
from itertools import cycle
from math import isfinite
from pathlib import Path

from adaptive_s2s.textutil import tokens
from inkling_duplex.phrases import speakable
from scripts.utterance_boundary.candidate import EXTENSION, sentences

CHUNKS = ("characters", "pieces", "bursts", "whole")
TOKEN = re.compile(r"\s*[\w]+|\s*[^\w\s]|\s+$")
MARK = re.compile(r"\[([^\[\]]+)\]|[|~]")


def sentence_pattern():
    source = Path("src/adaptive_s2s/tts.py").read_text()
    rules = [v.value for v in ast.parse(source).body if isinstance(v, ast.Assign)
             and any(getattr(t, "id", None) == "SENTENCE_GAP" for t in v.targets)]
    rule, = rules
    if ast.unparse(rule.func) != "re.compile" or len(rule.args) != 1 or rule.keywords:
        raise ValueError("Recheck the Kokoro sentence rule")
    return re.compile(ast.literal_eval(rule.args[0]))


GAP = sentence_pattern()


@dataclass(frozen=True, slots=True)
class Case:
    key: str
    family: str
    text: str
    spans: tuple[tuple[int, int], ...] = ()
    deadlines: tuple[tuple[int, int], ...] = ()

    @classmethod
    def annotated(cls, key, family, tagged):
        text, cursor = "", 0
        spans, targets = [], []
        for match in MARK.finditer(tagged):
            text += tagged[cursor:match.start()]
            before = len(speakable(text))
            if match[1]:
                text += match[1]
                spans.append((before, len(speakable(text))))
            else:
                targets.append((before, len(text), match[0] == "~"))
            cursor = match.end()
        text += tagged[cursor:]
        return cls(key, family, text, tuple(spans), tuple((end, deadline(text, i, wait)) for end, i, wait in targets))

    def protected(self, offset):
        return any(a < offset < b for a, b in self.spans)


def deadline(text, i, wait):
    if i >= len(text) or not text[i].isspace() or not text[i:].strip():
        raise ValueError("Expected whitespace and a continuation")
    return len(text) - len(text[i:].lstrip()) + 1 if wait else i + 1


def chunks(text, mode):
    if mode == "characters":
        return tuple(text)
    if mode == "pieces":
        return tuple(TOKEN.findall(text))
    if mode == "whole":
        return (text,)
    if mode == "bursts":
        out = []
        cursor = 0
        for size in cycle((1, 4, 2, 7, 1, 3, 5, 1)):
            if cursor >= len(text):
                break
            out.append(text[cursor:cursor + size])
            cursor += size
        return tuple(out)
    raise ValueError("Unknown chunk schedule")


@dataclass(frozen=True, slots=True)
class Schedule:
    pieces: tuple[str, ...]
    at: tuple[float, ...]
    eos: float

    @classmethod
    def steps(cls, pieces):
        return cls(tuple(pieces), tuple(range(1, len(pieces) + 1)), len(pieces) + 1)

    def check(self, text):
        if "".join(self.pieces) != text or len(self.pieces) != len(self.at):
            raise ValueError("Lost or duplicated pieces")
        times = (*self.at, self.eos)
        if not all(isfinite(x) and x >= 0 for x in times) or any(a > b for a, b in zip(times, times[1:])):
            raise ValueError("Invalid stream clock")


@dataclass(frozen=True, slots=True)
class Delivery:
    calls: int
    unsafe: tuple[int, ...]
    changed: bool
    token_loss: bool


def deliver(outputs, case, shared):
    position = 0
    spoken, unsafe = [], []
    for phrase in outputs:
        groups = sentences(phrase, GAP) if shared else GAP.split(phrase.strip())
        for part in groups:
            position += len(part)
            if case.protected(position):
                unsafe.append(position)
            if tokens(part):
                spoken.append(part)
            position += 1
    before, after = " ".join(outputs), " ".join(spoken)
    return Delivery(len(spoken), tuple(unsafe), before != after, tokens(before) != tokens(after))


@dataclass(frozen=True, slots=True)
class Outcome:
    cuts: tuple[int, ...]
    first: float
    render: float
    first_words: int
    unsafe: tuple[int, ...]
    unsafe_preview: tuple[int, ...]
    previewed: int
    reused: int
    timely: int
    early: bool
    cap_delay: bool
    violations: tuple[str, ...]
    legacy: Delivery
    shared: Delivery


def observe(factory, case, schedule, cap=0, check=True):
    schedule.check(case.text)
    stream = factory(first_max_words=cap)
    expected = speakable(case.text)
    pending = None
    first = render = schedule.eos
    cursor = previewed = reused = first_at = 0
    outputs, cuts, unsafe, guesses, violations = [], {}, [], [], []

    def send(phrase, at, consumed):
        nonlocal pending, reused, first, render, first_at
        match = pending is not None and pending[0] == phrase
        if not outputs:
            first_at, first = consumed, at
            render = pending[1] if match else at
        reused += match
        pending = None
        outputs.append(phrase)
        end = len(" ".join(outputs))
        cuts[end] = consumed
        if case.protected(end):
            unsafe.append(end)
        if not phrase or not expected.startswith(" ".join(outputs)):
            violations.append("nonprefix")

    for piece, at in zip(schedule.pieces, schedule.at, strict=True):
        cursor += len(piece)
        if not piece:
            continue
        for phrase in stream.feed(piece):
            send(phrase, at, cursor)
        before = stream.buffer, stream.emitted
        guess = stream.preview()
        if check and (guess != stream.preview() or before != (stream.buffer, stream.emitted)):
            violations.append("mutating_preview")
        if pending is not None and pending[0] == guess:
            continue
        if not guess:
            pending = None
            continue
        pending = guess, at
        previewed += 1
        end = len(" ".join([*outputs, guess]))
        if case.protected(end):
            guesses.append(end)
        if check:
            if guess != speakable(stream.buffer) or copy.copy(stream).flush() != [guess]:
                violations.append("bad_flush_preview")
            if copy.copy(stream).feed(" ") != [guess]:
                violations.append("bad_space_preview")
    for phrase in stream.flush():
        send(phrase, schedule.eos, len(case.text) + 1)
    if " ".join(outputs) != expected:
        violations.append("changed_text")
    if stream.flush() or stream.preview() is not None or stream.buffer or stream.emitted != len(outputs):
        violations.append("flush_state")
    steps = []
    consumed = 0
    for p in schedule.pieces:
        consumed += len(p)
        steps.append(consumed)

    def due(position):
        return next(t for t in steps if t >= position)

    timely = sum(end in cuts and cuts[end] <= due(pos) for end, pos in case.deadlines)
    early = bool(case.deadlines and 0 < first_at <= due(case.deadlines[0][1]))
    late = False
    if cap:
        edges = [m.end() for m in re.finditer(r"\S+\s", case.text) if speakable(m[0])]
        if len(edges) >= cap + EXTENSION:
            late = first_at > due(edges[cap + EXTENSION - 1])
    return Outcome(tuple(cuts), first, render, len(outputs[0].split()) if outputs else 0, tuple(unsafe),
                   tuple(guesses), previewed, reused, timely, early, late, tuple(violations),
                   deliver(outputs, case, False), deliver(outputs, case, True))
