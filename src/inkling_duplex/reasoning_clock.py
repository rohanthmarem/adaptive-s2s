from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from .reasoning_quantity import MINUTE, Quantity, Unsupported, Words

_EVENTS = [
    "appointment",
    "bus",
    "call",
    "class",
    "conference",
    "flight",
    "interview",
    "lesson",
    "meeting",
    "movie",
    "shift",
    "show",
    "slot",
    "train",
    "workshop",
]


@dataclass(frozen=True)
class Clock:
    minutes: int
    explicit: bool
    written: bool


def clock(words: Words) -> Clock:
    if words.take("noon", "midday"):
        return Clock(720, True, True)
    written = re.fullmatch(r"([0-9]{1,2}):([0-9]{2})", words.first)
    if written:
        words.word()
        hour, minute = map(int, written.groups())
    else:
        start = words.index
        hour = words.number()
        minute = 0
        if not words.take("o'clock"):
            if words.take("oh"):
                minute = words.number()
                if minute >= 10:
                    raise Unsupported
            else:
                saved = words.index
                try:
                    minute = words.number()
                except Unsupported:
                    words.index = saved
                else:
                    if minute < 10:
                        raise Unsupported
        if any("." in word or word == "point" for word in words.tokens[start : words.index]):
            raise Unsupported
    if hour % 1 or minute % 1 or not 0 <= hour < 24 or not 0 <= minute < 60:
        raise Unsupported
    period = words.take("am", "pm", "a m", "p m")
    if period:
        if not 1 <= hour <= 12:
            raise Unsupported
        hour = hour % 12 + 12 * period.startswith("p")
    explicit = bool(period or hour == 0 or hour > 12 or (written and written[1].startswith("0")))
    return Clock(int(hour * 60 + minute), explicit, bool(written and not period))


@dataclass(frozen=True)
class Interval:
    start: Clock
    end: Clock
    duration: Fraction = Fraction(0)

    def gap(self) -> Quantity | None:
        if not ((self.start.explicit and self.end.explicit) or (self.start.written and self.end.written)):
            return None
        if self.end.minutes < self.start.minutes:
            return None
        minutes = self.end.minutes - self.start.minutes - self.duration
        if minutes < 0:
            raise Unsupported
        return Quantity(minutes, MINUTE)


@dataclass(frozen=True)
class Offset:
    reference: Clock
    minutes: int

    def time(self) -> str:
        absolute = self.reference.minutes + self.minutes
        if not self.reference.explicit:
            hour, minute = divmod(absolute % 720, 60)
            return f"{hour or 12}:{minute:02}"
        if not 0 <= absolute < 1440:
            raise Unsupported
        hour, minute = divmod(absolute, 60)
        return f"{hour % 12 or 12}:{minute:02} {'AM' if hour < 12 else 'PM'}"


def offset(words: Words) -> Offset:
    duration = words.quantity().in_unit(MINUTE)
    if duration % 1 or not 0 < duration < 1440:
        raise Unsupported
    direction = words.need("before", "after")
    return Offset(clock(words), int(duration) if direction == "after" else -int(duration))


def time_range(words: Words) -> Interval:
    opener = words.need("from", "between")
    start = clock(words)
    if opener == "from":
        words.need("to", "until", "till")
    else:
        words.need("and")
    return Interval(start, clock(words))


def _event(words: Words) -> tuple[str, str]:
    words.take("my", "our", "the", "a", "an")
    order = words.take("first", "next", "second", "last", "following", "another")
    return words.need(*_EVENTS), order


def schedule(words: Words) -> tuple[Interval, str, str]:
    words.take("if")
    first, earlier = _event(words)
    starts = words.take("starts at", "begins at", "is at")
    if not starts:
        words.need("finishes at", "ends at", "gets in at", "arrives at", "lets out at")
    start = clock(words)
    duration = Fraction(0)
    if starts:
        words.take(",")
        if words.take("and", "it"):
            words.need("lasts for", "lasts", "runs for", "goes for", "takes")
        else:
            words.need("for")
        duration = words.quantity().in_unit(MINUTE)
        if not 0 < duration < 1440:
            raise Unsupported
    words.take(",", ".")
    words.take("and", "then")
    second, later = _event(words)
    if first == second and (later in ("", "first", earlier) or earlier == "last"):
        raise Unsupported
    words.need("starts at", "begins at", "leaves at", "departs at", "is at")
    end = clock(words)
    words.take("on the same day", "the same day")
    words.take(",", ".")
    return Interval(start, end, duration), first, second


def gap_scope(words: Words, first: str, second: str) -> None:
    if words.take("between them", "between the two", "in between", "to spare", "free", "left"):
        return
    if words.take("between"):
        words.take("the", "my", "our")
        if first == second and words.take(first + ("es" if first in {"bus", "class"} else "s")):
            return
        words.need(first)
        words.need("and")
        words.take("the", "my", "our")
        words.need(second)
