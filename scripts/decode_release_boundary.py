from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

from inkling_duplex.llm import END, END_SAMPLING, TEXT, THINKING, ThinkingStripper
from inkling_duplex.phrases import CLAUSE_END, SENTENCE_END, PhraseSplitter, plain_typography, speakable

LEAD = re.compile(r"^\s*(Oh|Ah|Ha|Ooh|Wow|Whoa|Ouch|Yikes)([,!]) (.+)", re.DOTALL)
SUBJECTS = (
    "that's",
    "it's",
    "that is",
    "that was",
    "that sounds",
    "this is",
    "this was",
    "you've",
    "you're",
    "we've",
    "we're",
    "there's",
    "I can",
    "I see",
    "I'm",
)
NEGATION = ("no", "not", "never", "neither", "none", "nothing", "nobody", "hardly", "without", "n't")
ABBREVIATION = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|mt|ft|rev|hon|capt|gen|inc|ltd|corp|vs|etc|fig|dept|"
    r"apt|bldg|ave|blvd|rd|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|[a-z])\.|(?:\b[a-z]\.){2,}|\d[.:,])$",
    re.IGNORECASE,
)
ACK = re.compile(
    r"^(?:got it|sounds good|all right|I see|I hear you|I understand|of course|thank you|no problem|"
    r"oh (?:nice|okay|wow|no|yeah)|that's (?:fine|great|okay)|that makes sense)[,;]$",
    re.IGNORECASE,
)
RISK = re.compile(
    r"\b(?:not|never|neither|no|nor|unless|except|but|or|and|minus|plus|if|to|for|the|a|an)\b[,;:]$", re.IGNORECASE
)
UNSAFE = re.compile(r"(?:\|>|\ufffd|\]\(|\x00|https?://|\bwww\.|~~~|\x60\x60\x60)")
STALL_S = 0.240


def complete(raw):
    text = plain_typography(raw.strip())
    return (
        text.count('"') % 2 == 0
        and all(text.count(a) == text.count(b) for a, b in ("()", "[]", "{}"))
        and all(text.count(mark) % 2 == 0 for mark in ("**", "__", "*", "_", "`"))
        and not UNSAFE.search(text)
    )


def early(raw):
    match = LEAD.match(plain_typography(raw))
    if not match:
        return None, False
    rest = match[3]
    if match[2] == "!" and rest.startswith(("That", "This", "It", "We", "You")):
        rest = rest[:1].lower() + rest[1:]
    for subject in SUBJECTS:
        if len(rest) >= 3 and subject.startswith(rest):
            return match.end(2), False
        if rest.startswith(subject + " "):
            word = re.match(r"[a-z]+", rest[len(subject) + 1 :])
            if word is None:
                return None, False
            value = word[0]
            if value in NEGATION:
                return None, False
            return match.end(2), not any(neg.startswith(value) for neg in NEGATION)
    return None, False


class Protected(PhraseSplitter):
    def __init__(self, split):
        super().__init__()
        self.split = split
        self.stalled = False

    def _cut(self, raw):
        if not self.emitted and self.split and not self.stalled:
            lead, ready = early(raw)
            if lead and ready:
                return lead
        for match in SENTENCE_END.finditer(raw):
            part = raw[: match.end()].strip()
            if (
                len(speakable(part).split()) >= 2
                and complete(part)
                and not ABBREVIATION.search(part)
                and not re.search(r"\bNo\.$", part)
                and not part.endswith(("...", "…"))
                and not re.search(r"(?:^|\s)\d+\.$", part)
            ):
                return match.end()
        if not self.emitted:
            for match in CLAUSE_END.finditer(raw):
                part = raw[: match.end()]
                clean = speakable(part)
                sentence = re.fullmatch(
                    r"(?:The|Your|Our|This|Their|My) [a-z]+ (?:is|was|will|can|[a-z]{3,}s|[a-z]{3,}ed) [a-z ]+,", clean
                )
                link = re.match(r"(?:so|but|because|though|since|while|although)\s", raw[match.end() :])
                if complete(part) and (ACK.fullmatch(clean) or sentence and link) and not RISK.search(clean):
                    return match.end()
        return -1

    def preview(self):
        if not self.emitted and self.split and not self.stalled:
            cut, _ = early(self.buffer)
            if cut:
                return speakable(self.buffer[:cut])
        return super().preview() if not self.stalled else None


class Invalid(Exception):
    pass


class Public:
    def __init__(self):
        self.partial = ""
        self.hidden = False
        self.ended = False
        self.seen = ""

    def feed(self, piece):
        public = []
        for char in piece:
            if self.ended:
                break
            if self.partial or char == "<":
                self.partial += char
                if self.partial == THINKING:
                    self.hidden = True
                elif self.partial == TEXT:
                    self.hidden = False
                elif self.partial in (END, END_SAMPLING):
                    if self.hidden:
                        raise Invalid
                    self.ended = True
                elif any(tag.startswith(self.partial) for tag in (THINKING, TEXT, END, END_SAMPLING)):
                    continue
                else:
                    raise Invalid
                self.partial = ""
            elif not self.hidden:
                if char not in "\t\n\r" and unicodedata.category(char).startswith("C"):
                    raise Invalid
                public.append(char)
        value = "".join(public)
        self.seen += value
        if UNSAFE.search(self.seen):
            raise Invalid
        return value

    def flush(self):
        if self.hidden or self.partial or not complete(self.seen):
            raise Invalid
        return ""


@dataclass(frozen=True)
class Event:
    at: float
    op: str
    text: str | None = None


class Stream:
    def __init__(self, mode="lead"):
        self.safe = mode in {"guarded", "lead"}
        if self.safe:
            self.splitter = Protected(mode == "lead")
            self.clean = Public()
        else:
            self.splitter = PhraseSplitter(
                **{
                    "default": {},
                    "current": {},
                    "min1": {"first_min_words": 1},
                    "cap4": {"first_max_words": 4},
                    "cap2": {"first_max_words": 2},
                }[mode]
            )
            self.clean = ThinkingStripper()
        self.preview = mode != "default"
        self.last = None
        self.pending = None
        self.ended = False
        self.aborted = False

    def _clock(self, at):
        if not math.isfinite(at) or at < 0 or self.last is not None and at < self.last:
            raise ValueError("Nonmonotonic event")
        self.last = at

    def _offer(self, at, proposal):
        if self.pending == proposal:
            return []
        self.pending = proposal
        return [Event(at, "preview", proposal)]

    def stall(self, at):
        if self.ended or self.last is None or at - self.last < STALL_S:
            return []
        if self.safe:
            self.splitter.stalled = True
        return self._offer(at, None)

    def abort(self, at):
        if self.ended:
            return []
        self._clock(at)
        self.ended = self.aborted = True
        self.splitter.buffer = ""
        return self._offer(at, None) + [Event(at, "abort")]

    def _commit(self, at, phrases):
        events = []
        for phrase in phrases:
            if self.safe and not any(c.isalnum() for c in phrase):
                raise Invalid
            events.append(Event(at, "confirm", phrase))
            self.pending = None
        return events

    def feed(self, piece, at):
        if self.ended:
            return []
        pending = self.stall(at) if self.safe else []
        self._clock(at)
        try:
            text = self.clean.feed(piece)
            if not text:
                return pending
            pending.extend(self._commit(at, self.splitter.feed(text)))
            if self.preview:
                pending.extend(self._offer(at, self.splitter.preview()))
            return pending
        except Invalid:
            return self.abort(at)

    def finish(self, at):
        if self.ended:
            return []
        self._clock(at)
        try:
            tail = self.clean.flush()
            events = self._commit(at, self.splitter.feed(tail) + self.splitter.flush())
        except Invalid:
            return self.abort(at)
        if self.safe and not self.splitter.emitted:
            return self.abort(at)
        self.ended = True
        return events + self._offer(at, None) + [Event(at, "end")]


def events(row, mode):
    stream = Stream(mode)
    result = []
    for piece, at in zip(row["pieces"], row["token_times"], strict=True):
        result.extend(stream.feed(piece, at))
    result.extend(stream.finish(row["total_s"]))
    return result
