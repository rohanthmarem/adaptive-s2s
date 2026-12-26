from __future__ import annotations

import operator
import re
from dataclasses import dataclass
from fractions import Fraction

from .reasoning_quantity import MINUTE, Quantity, Unsupported, Words

_EVENTS = [
    "dentist appointment",
    "doctor's appointment",
    "doctor appointment",
    "appointment",
    "break",
    "bus",
    "call",
    "class",
    "conference",
    "concert",
    "exam",
    "flight",
    "interview",
    "lab",
    "lecture",
    "lesson",
    "meeting",
    "movie",
    "practice",
    "rehearsal",
    "ride",
    "run",
    "session",
    "shift",
    "show",
    "slot",
    "talk",
    "train",
    "walk",
    "workout",
    "workshop",
]
_BEGIN = ("starts at", "begins at", "leaves at", "departs at", "goes at", "comes at", "is at")
_END = ("finishes at", "ends at", "gets in at", "arrives at", "lets out at", "wraps up at")
_NOW = ("it's", "it is", "the time is")
_DEADLINES = {"before": operator.lt, "by": operator.le, "after": operator.gt, "at": operator.eq}


@dataclass(frozen=True)
class Clock:
    minutes: int
    explicit: bool
    unmarked_minutes: bool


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
    period = words.take(
        "am", "pm", "a m", "p m", "in the morning", "in the afternoon", "in the evening", "tonight"
    )
    if period:
        if not 1 <= hour <= 12 or (period.startswith(("in ", "tonight")) and hour == 12):
            raise Unsupported
        hour = hour % 12 + 12 * (period not in ("a m", "am", "in the morning"))
    explicit = bool(period or hour == 0 or hour > 12 or (written and written[1].startswith("0")))
    return Clock(int(hour * 60 + minute), explicit, bool((written or minute) and not period))


@dataclass(frozen=True)
class Interval:
    start: Clock
    end: Clock
    duration: Fraction = Fraction(0)

    def gap(self) -> Quantity | None:
        if not (
            (self.start.explicit and self.end.explicit)
            or (self.start.unmarked_minutes and self.end.unmarked_minutes)
        ):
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


def _event(words: Words, previous: str = "") -> tuple[str, str]:
    words.take("my", "our", "the", "a", "an")
    order = words.take("first", "next", "second", "last", "following", "another")
    if previous and order and words.take("one"):
        return previous, order
    return words.need(*_EVENTS), order


def activity_window(words: Words) -> Interval:
    _event(words)
    words.take("that runs", "running", "scheduled")
    return time_range(words)


def fit_in_window(words: Words, *, verb_after: bool = False) -> tuple[Interval, Quantity]:
    if words.first in ("an", "a") and words.following not in ("hour", "minute", "second", "quarter"):
        words.word()
    if words.take("half hour"):
        duration = Quantity(Fraction(30), MINUTE)
    else:
        duration = words.quantity()
    if duration.in_unit(MINUTE) <= 0:
        raise Unsupported
    words.need(*_EVENTS)
    if verb_after:
        words.need("fit")
    return time_range(words), duration


@dataclass(frozen=True)
class Deadline:
    start: Clock
    duration: int
    relation: str
    target: Clock
    subject: str

    def result(self) -> tuple[bool, str] | None:
        window = Interval(self.start, self.target).gap()
        if window is None:
            return None
        meets = _DEADLINES[self.relation](self.duration, window.value)
        return meets, f"{self.subject} at {Offset(self.start, self.duration).time()}"


def _deadline(words: Words, start: Clock, duration: Fraction, subject: str) -> Deadline:
    if duration % 1 or not 0 < duration < 1440:
        raise Unsupported
    return Deadline(start, int(duration), words.need(*_DEADLINES), clock(words), subject)


def _personal_deadline(words: Words, actor: str) -> Deadline:
    travel = words.take("leave at", "set off at", "depart at")
    if not travel:
        words.need("start at", "begin at")
    start = clock(words)
    words.take(".", ",")
    words.take("and")
    if travel:
        words.need("the drive", "the journey", "the trip", "the ride", "the walk", "it")
        words.need("takes", "will take")
    else:
        words.need("work for", "it takes me" if actor == "i" else "it takes us", "it takes", "it lasts")
    duration = words.quantity().in_unit(MINUTE)
    words.take(".", ",")
    words.need(f"will {actor}", f"do {actor}")
    if travel:
        words.need("arrive", "get there")
    else:
        words.need("finish", "be done")
    return _deadline(words, start, duration, "you'd arrive" if travel else "you'd finish")


def schedule(words: Words) -> tuple[Interval, str, str] | Deadline:
    words.take("if")
    if actor := words.take("i", "we"):
        return _personal_deadline(words, actor)
    if words.take(*_NOW):
        start = clock(words)
        words.take("now")
        words.take(".", ",")
        words.take("and")
        _event(words)
        words.need(*_BEGIN)
        end = clock(words)
        words.take(".", ",")
        return Interval(start, end), "", ""
    first, earlier = _event(words)
    if words.following in ("from", "between") and words.take("runs", "goes", "is"):
        interval = time_range(words)
        words.take(".", ",")
        return interval, "", ""
    starts = words.take(*_BEGIN)
    if not starts:
        words.need(*_END)
    start = clock(words)
    duration = Fraction(0)
    if starts:
        words.take(",", ".")
        words.take("and")
        if words.take(*_NOW):
            now = clock(words)
            words.need("now")
            words.take(",", ".")
            return Interval(now, start), "", ""
        words.take("it")
        words.need("lasts for", "lasts", "runs for", "goes for", "takes", "for")
        duration = words.quantity().in_unit(MINUTE)
        if not 0 < duration < 1440:
            raise Unsupported
    words.take(",", ".")
    if starts and words.take("will it", "does it"):
        words.need("end", "finish", "be over")
        return _deadline(words, start, duration, "it would end")
    words.take("and", "then")
    second, later = _event(words, first)
    if first == second and (later in ("", "first", earlier) or earlier == "last"):
        raise Unsupported
    words.need(*_BEGIN)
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
