from __future__ import annotations

from dataclasses import dataclass

from .reasoning_clock import Clock
from .reasoning_language import Sentence, vocabulary
from .reasoning_program import Code, Program, require
from .reasoning_quantity import MINUTE

ACTIVITIES = vocabulary(
    "run running walk walking drive driving trip travel traveling ride riding commute "
    "commuting wait waiting work working workout training exercise shower break rest lunch "
    "dinner breakfast coffee nap swim shift class course lecture lab school practice "
    "rehearsal drill interview meeting session appointment booking test exam workshop call "
    "conference presentation talk show movie film play game cycle lesson visit stop concert "
    "ferry bus train flight tram taxi plane home office campus station gate event task slot "
    "connection transfer job pickup journey route checkin"
)
_TASK = vocabulary("take takes taking lasts last lasting runs running need needs require requires for plus")
_TIME = (
    vocabulary(
        "a an the my our your me us i we it it's i'm we're i've we've that this both there them "
        "first next second one day to from at of by before after between in and on then if with "
        "until till behind ahead as left free away now spare time minutes long much many how gap "
        "delay enough room have has got get gets make back reach arrive arrives leave leaves "
        "leaving head depart departs departing go goes start starts starting begin begins "
        "beginning finish finishes finished finishing end ends ending over done ready complete "
        "completed out is are do does can could will would be still fit into available deadline "
        "early for ordered followed later remaining open total together altogether"
    )
    | _TASK
    | ACTIVITIES
    | {".", ",", "@"}
)
_ASK = vocabulary("is are do does can could will would have how")
_ANCHORS = vocabulary("at from until till by to before after between and is it's now deadline")
_PERSONAL = vocabulary("start starting begin leave leaving depart departing go head")
_BOUNDARIES = {"before": "gt", "by": "ge", "after": "lt"}


@dataclass(frozen=True)
class Mention:
    index: int
    preceding: tuple[str, ...]
    following: tuple[str, ...]

    @property
    def role(self) -> str:
        left = set(self.preceding)
        if self.following[:1] == ("now",) or "it's" in left or self.preceding[-2:] == ("it", "is"):
            return "now"
        if left & {"before", "by", "after", "until", "till", "deadline", "to"} and not left & _PERSONAL:
            return "end"
        if left & {"from", "between"} or (left & {"i", "we", "i'm", "we're"} and left & _PERSONAL):
            return "start"
        return "event"


def _mentions(s: Sentence) -> list[Mention]:
    positions = [i for i, x in enumerate(s.tokens) if isinstance(x, int)]
    result = []
    for i, pos in enumerate(positions):
        prev = positions[i - 1] + 1 if i else 0
        following = positions[i + 1] if i + 1 < len(positions) else len(s.tokens)
        before = s.tokens[prev:pos]
        if "." in before:
            before = before[len(before) - before[::-1].index(".") :]
        result.append(Mention(i, before, s.tokens[pos + 1 : following]))
    return result


def _window(s: Sentence, clocks: list[Mention]) -> Code:
    require(len(clocks) == 2, "clock_count")
    a, b = clocks
    require(all(set(t.preceding) & _ANCHORS for t in clocks), "unbound_time")
    if a.role == "end" or b.role == "now" or (b.role == "start" and a.role != "now"):
        a, b = b, a
    require(a.role != "end" and b.role != "now" and (b.role != "start" or a.role == "now"), "clock_roles")
    if "day" in s.tokens:
        require(s.tokens.count("day") == 1 and b.following[:3] == ("the", "next", "day"), "day_scope")
        return (a.index, b.index, "overnight")
    return (a.index, b.index, "elapsed")


def _duration_total(activities: list[Mention]) -> Code:
    code = ()
    for activity in activities:
        if code:
            require(set(activity.preceding) & {"plus", "then", "followed"}, "simultaneous")
        code += (activity.index, "add") if code else (activity.index,)
    return code


def _query(s: Sentence) -> int:
    starts = []
    for i, token in enumerate(s.tokens):
        if token not in _ASK:
            continue
        if (
            i == 0
            or s.tokens[i - 1] in (",", ".")
            or s.tokens[i + 1 : i + 2] in (("i",), ("we",), ("there",), ("that",))
        ):
            starts.append(i)
    require(len(starts) == 1, "single_question")
    return starts[0]


def timeline(s: Sentence) -> Program:
    require(all(isinstance(t, int) or t in _TIME for t in s.tokens), "timeline_vocabulary")
    start = _query(s)
    query = s.tokens[start:]
    if query[0] in ("do", "does", "can", "will", "would", "could", "have"):
        require(
            len(query) > 2
            and query[1] in {"i", "we", "it", "that", "the", "there", "my", "our", "this"}
            and not isinstance(query[2], int),
            "request_subject",
        )
    tail = set(query)
    mentions = _mentions(s)
    clocks = [m for m in mentions if isinstance(s.facts[m.index], Clock)]
    durations = [m for m in mentions if m not in clocks]
    require(all(isinstance(q, Clock) or q.unit.domain == "duration" for q in s.facts), "non_duration")
    require(all(s.facts[d.index].value > 0 for d in durations), "duration_range")
    if not clocks:
        require(len(durations) >= 2 and "enough" in durations[0].following and start == 0, "time_capacity")
        require("for" in durations[1].preceding, "time_capacity")
        return Program(s.facts, (0,), "ge", _duration_total(durations[1:]))
    window = _window(s, clocks)
    last = set(mentions[-1].following)
    require(
        not last & {"before", "after", "by"} or ("deadline" in last and s.tokens.count("deadline") == 2),
        "unbound_event",
    )
    if tail & {"travel", "home", "commute", "station", "make", "reach"}:
        require(any(set(d.preceding) & _TASK for d in durations), "missing_travel")
    threshold = None
    if s.relation:
        marked = [d for d in durations if d.preceding[-1:] == ("@",) or d.following[:1] == ("@",)]
        require(len(marked) == 1 and start < s.tokens.index("@"), "threshold")
        threshold = marked[0]
    elif query[0] != "how":
        asks = [d for d in durations if d.index in query and not set(d.preceding) & (_TASK - {"for"})]
        require(len(asks) <= 1, "multiple_demands")
        if asks and tail & {
            "have",
            "got",
            "gap",
            "free",
            "left",
            "leave",
            "fit",
            "enough",
            "spare",
            "time",
            "there",
        }:
            threshold = asks[0]
    work = [d for d in durations if d is not threshold]
    require(all(set(d.preceding) & _TASK for d in work), "unbound_duration")
    for anchor in clocks:
        subject = set(anchor.preceding) & ACTIVITIES
        if subject and set(anchor.preceding) & {"starts", "begins"}:
            for duration in work:
                if duration.index == anchor.index + 1 and "then" not in duration.preceding:
                    require(not (set(duration.preceding) & ACTIVITIES - subject), "changed_activity")
    needed = _duration_total(work)
    if threshold is not None or query[0] == "how":
        remaining = window + needed + ("remaining",) if work else window
        if threshold is not None:
            return Program(s.facts, remaining, s.relation or "ge", (threshold.index,))
        require(not s.relation and tail & {"long", "time", "minutes"}, "time_request")
        return Program(s.facts, remaining, requested=MINUTE)
    require(
        needed
        and tail
        & {
            "end",
            "done",
            "finish",
            "finished",
            "be",
            "ready",
            "arrive",
            "reach",
            "back",
            "make",
            "enough",
            "complete",
            "over",
            "get",
        },
        "missing_criterion",
    )
    boundaries = [x for x in s.tokens if x in _BOUNDARIES]
    require(len(boundaries) == 1, "deadline")
    return Program(s.facts, window, _BOUNDARIES[boundaries[0]], needed)
