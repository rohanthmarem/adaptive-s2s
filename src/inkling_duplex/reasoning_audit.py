from __future__ import annotations

import re

from .reasoning_clock import Clock
from .reasoning_language import COUNTS, Sentence, vocabulary
from .reasoning_program import Program, require
from .reasoning_quantity import Quantity
from .reasoning_timeline import ACTIVITIES

_QUESTION = re.compile(
    r"(?:^|[.,]\s*)(?:is|are|does|do|would|can|could|will|have|how|what|calculate|compute)\b|"
    r"\b(?:do|can|could|will|would|have) (?:i|we)\b|\bis (?:that|it|there)\b"
)
_CAPACITY = re.compile(r"\b(?:free|have|to spare|left|fit|enough time|time for)\b")
_TEMPORAL = vocabulary("starts begins departs comes goes gets leaves arrives finishes ends")
_PREDICATES = _TEMPORAL | vocabulary(
    "is at on takes take lasts runs goes for from to between needs requires home"
)
_BUSY = vocabulary("call class meeting event appointment lecture interview shift flight movie session exam")
_CHANGE = vocabulary(
    "give gave sell sold lose lost spend spent use used remove removed donate donated eat ate "
    "get got find found buy bought receive received earn earned collect collected add added "
    "gain gained win won"
)


def _clock_scope(s: Sentence, raw: str) -> None:
    tokens = s.tokens
    points = [i for i, t in enumerate(tokens) if isinstance(t, int) and isinstance(s.facts[t], Clock)]
    measures = [i for i, t in enumerate(tokens) if isinstance(t, int) and isinstance(s.facts[t], Quantity)]
    require(not set(tokens) & {"later", "behind", "ahead"}, "unresolved_modifier")
    if "early" in tokens:
        require(tokens[tokens.index("early") + 1 : tokens.index("early") + 2] == ("enough",), "early")
    identities = []
    for i, token in enumerate(tokens):
        if token in ACTIVITIES:
            duration_modifier = (
                i - 1 in measures or i >= 2 and i - 1 in points and tokens[i - 2] in ("our", "the", "my")
            )
            predicate = i + 1 < len(tokens) and tokens[i + 1] in _PREDICATES
            require(
                duration_modifier
                or predicate
                or token == "break"
                and i + 1 < len(tokens)
                and tokens[i + 1] in ("of", "@"),
                "unbound_activity",
            )
        if token in ("go", "head", "depart", "begin", "start"):
            require(tokens[i + 1 : i + 2] in (("at",), ("by",)), "unbound_predicate")
            require(i > 0 and tokens[i - 1] in ("i", "we", "to", "can", "then", "and"), "unbound_actor")
        if token in ("left", "away"):
            require(i - 1 in measures or tokens[i - 1 : i] == ("time",), "unbound_duration")
        if token == "minutes":
            require(tokens[i - 2 : i] == ("how", "many"), "unbound_unit")
        if token == "now":
            require(
                i - 1 in points
                and tokens[i - 2] in ("it's", "is")
                or i + 1 in points
                and i
                and tokens[i - 1] == "is",
                "now_scope",
            )
        if token == "at":
            require(i + 1 in points, "unbound_time")
        if token in ("before", "by", "after"):
            anchor = next((j for j in points if j > i), len(tokens))
            scope = tokens[i + 1 : anchor]
            require(
                not scope
                or scope in (("my",), ("our",), ("the",), ("the", "deadline"), ("my", "deadline"))
                or len(scope) <= 3
                and scope[-1] == "at"
                and set(scope) & ACTIVITIES,
                "unbound_boundary",
            )
        if token in _TEMPORAL:
            require(i + 1 in points or i + 2 in points, "unbound_predicate")
        if token in ("first", "next", "second") and i + 1 < len(tokens):
            identity = (token, tokens[i + 1])
            require(identity not in identities, "repeated_event")
            identities.append(identity)
    if not points:
        require(
            not set(tokens[measures[-1] + 1 :]) & {"and", "then", "plus", "to", "for", "with"}, "missing_step"
        )
        return
    if "flight" in tokens:
        require(not (set(tokens) & {"leaves", "departs"} and set(tokens) & {"arrives", "gets"}), "time_zone")
    if _CAPACITY.search(raw):
        head = set(tokens[: points[0]])
        middle = set(tokens[points[0] + 1 : points[1]])
        if head & _BUSY:
            require(not ({"from", "between"} & head), "occupied_window")
            if head & {"starts", "begins"} and middle & {"ends", "finishes"}:
                require(bool(middle & _BUSY - head), "occupied_window")
    if measures and measures[-1] > points[-1]:
        suffix = tokens[measures[-1] + 1 :]
        if "to" in suffix:
            require(suffix == ("to", "spare"), "unstated_travel")
        require(
            not set(suffix) & {"for", "and", "plus", "then", "with", "need", "now", "at", "from"},
            "unsupported_scope",
        )


def _inventory_scope(s: Sentence, program: Program) -> None:
    events = 0
    for i, t in enumerate(s.tokens):
        before = s.tokens[:i]
        if t in COUNTS and not (t == "room" and s.tokens[i + 1 : i + 2] == ("for",)):
            require(before[-1:] == ("each",) or before[-2:] == ("how", "many"), "unbound_entity")
        if t in _CHANGE and not (t == "got" and before[-1:] in (("i've",), ("we've",))):
            events += 1
    require(events == sum(op in ("remaining", "add") for op in program.left), "transfer_count")
    require("after" not in s.tokens, "transfer_order")
    if "groups" in program.left:
        require(s.tokens.count("each") <= 2 and s.tokens[-1] not in _CHANGE, "rate_scope")


def audit(text: str, s: Sentence, program: Program) -> None:
    raw = text.lower().strip()
    require("?" in text or _QUESTION.search(raw), "assertion")
    for i, t in enumerate(s.tokens):
        if t == "if":
            require(
                i == 0 or s.tokens[i - 1] in (".", ",", "and") or isinstance(s.tokens[i - 1], int),
                "conditional_scope",
            )
        if t in ("away", "left"):
            require(
                i > 0
                and (
                    isinstance(s.tokens[i - 1], int)
                    or s.tokens[i - 1] in {"gave", "give", "gives", "time", "have", "are", "is"}
                ),
                "unbound_modifier",
            )
        require(t != "per", "unbound_rate")
    require(
        not re.search(
            r"\b(?:at least|over|less than|more than|under|at most)\s+(?:two|three|\d+)\s+(?:or|and)\s+\d+\b",
            raw,
        ),
        "multiple_bounds",
    )
    if (
        any(isinstance(q, Clock) for q in s.facts)
        or "enough" in s.tokens
        and all(q.unit.domain == "duration" for q in s.facts)
    ):
        _clock_scope(s, raw)
    elif "how" in s.tokens and "many" in s.tokens and s.tokens[0] != "how":
        require(all(q.unit.domain == "count" for q in program.facts), "story_units")
        require(program.facts[-1].unit.plural in s.tokens[s.tokens.index("how") :], "requested_entity")
    elif any(q.unit.domain == "count" for q in s.facts) or set(s.tokens) & {"have", "has", "had", "budget"}:
        _inventory_scope(s, program)
