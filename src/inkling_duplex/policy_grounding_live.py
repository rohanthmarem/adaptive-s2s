from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from .policy import ReplyPlan, ReplyTurn
from .policy_grounding import (
    _BOOKING_CONTEXT,
    _OFFSET,
    _ONGOING,
    _request_words,
    _schedule_field,
    grounded_lookup,
)
from .policy_planner import _PREAMBLE

if TYPE_CHECKING:
    from .llm import Turn


_TASK = re.compile(
    r"\b(?:role[ -]?play|pretend|in character|imagine you're|the role of|"
    r"(?:respond|answer|reply|talk|speak|write) (?:to me )?(?:in|using)|"
    r"only use|for (?:this|the whole) (?:conversation|chat|session)|"
    r"(?:repeat|translate|correct|rewrite|transcribe) (?:all|every|everything)|"
    r"(?:always|continue to|keep) (?:give|use|respond|write|say|speak|answer|repl)\w*|"
    r"(?:all|every) (?:my |your |our )?(?:questions?|answers?|responses?|replies|messages?))\b"
)
_PREFACE = re.compile(r"^(?:(?:thanks|thank you|great|okay|ok|i see)[.,!]? +){1,2}", re.IGNORECASE)
_OPEN_OFFER = re.compile(r"\b(?:anything|something) else\b", re.IGNORECASE)
_ACTION = re.compile(
    r"\b(?:book|reserve|cancel|change|reschedule|confirm|approve|submit|post|send|pay|proceed|purchase|buy|order)\b",
    re.IGNORECASE,
)
_AFFIRM = re.compile(r"^(?:yes|yeah|yep)[.,!]? +(?:and )?", re.IGNORECASE)
_SOURCE_PREFIX = re.compile(r"^(?:yes|yeah|okay|ok|sure|no problem|of course)[.,!]? +", re.IGNORECASE)
_VEHICLE = re.compile(r"\b(train|flight|bus|plane|shuttle)(?:es|s)?\b")
_FOLLOW_UP = re.compile(
    r"(?:(?:at )?what time is (?:my|our|the) (arrival|departure)|"
    r"(?:when|(?:at )?what time) (?:will|do|does) (?:i|we|it|this|that) (leave|depart|arrive|land|get in))"
)
_TIMETABLE = re.compile(
    r"\b(?:departures|arrivals|(?:trains|buses|flights) run|every (?:\w+ )?(?:hours?|minutes?)|"
    r"early morning|late evening|every half hour|(?:quarter|half) (?:past|to))\b"
)
_ASK = re.compile(
    r"^(?:what is|what was|what'?s|do you have|is there|(?:may|could|can) i (?:also )?(?:please )?(?:get|have)|"
    r"(?:would|could|can) you (?:please )?(?:tell me|provide(?: me)?(?: with)?|remind me)|"
    r"(?:please )?(?:tell me|remind me)|i(?:'?d| would) like(?: to know)?|"
    r"i(?:'?ll| will)? (?:also |just )?need(?: to know)?) "
)
_NOUN = re.compile(
    r"(?:(?:the|my|our|a|that|an) )?(?:(?:bus|train|flight|plane|shuttle|booking|reservation) )?"
    r"(?:exact |scheduled )?(?:(?P<time>arrival|departure|leaving|landing) time|"
    r"(?P<booking>reference(?: (?:number|code))?|confirmation (?:number|code)))"
    r"(?: (?:for|of|on) (?:the|my|our|this|that) (?:particular )?(?:train|bus|flight|plane|shuttle|reservation|booking|ticket))?"
    r"(?: please| as well)?"
)
_PREFERENCE = re.compile(
    r"^(?:any ?time (?:after|before)|"
    r"(?:i |we |i'?m |we'?re |i'?d |we'?d )(?:am |are |would |also |will be )?"
    r"(?:like|looking for|want|need|prefer|hope|was hoping|were hoping|leaving from|departing from))\b"
)
_LIMIT = re.compile(
    r"\b(?:before|after|by|no earlier than|no later than) "
    r"(?:\d{1,2}(?::?\d\d)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|noon|midnight)"
    r"(?: ?[ap]m)?\b"
)
_ASSERTED = re.compile(
    r"\b(?:ticket|timetable|confirm(?:ed|ation)?|notice|says?|schedule|booked|actual|"
    r"(?:my|our|the) (?:train|flight|bus|plane) (?:is|arrives|leaves|departs|lands))\b"
)
_TIME_CLUE = re.compile(
    r"\d|\b(?:morning|afternoon|night|evening|lunch|breakfast|dinner|midday|sunset|dusk|dawn|"
    r"sunrise|early|late|hours?|minutes?|noon|midnight|o'clock|quarter|half|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
)
_REFERENCE = re.compile(r"\b(?:reference|booking number|reservation number|confirmation (?:code|number))\b")
_IDENTIFIER = re.compile(
    r"\b(?:confirmation|reference|code|number)\b\s*(?:is\b)?\s*:?\s+(?=[a-z0-9]*\d)(?=[a-z0-9]*[a-z])[a-z0-9]{4,}\b"
)
_OTHER_ID = re.compile(r"\b(?:room|seat|rail|train|flight|phone|postal|zip|post|tracking|platform|ticket)$")


def _pending_question(history: Sequence[Turn]) -> str:
    for turn in reversed(history):
        if turn.role != "assistant":
            break
        if "?" in turn.text:
            return re.split(r"[.!?]\s+", turn.text.rpartition("?")[0])[-1]
    return ""


def _standalone(text: str, history: Sequence[Turn], pending: str) -> str:
    clean = _PREFACE.sub("", _PREAMBLE.sub("", text))
    if _AFFIRM.match(clean) and _OPEN_OFFER.search(pending):
        clean = _PREFACE.sub("", _AFFIRM.sub("", clean))
    if re.search(r"""["“”]|\s['‘]|[.?!;] |,(?! please[.?!]?$)""", clean, re.IGNORECASE):
        return text
    words = ReplyTurn.parse(clean).words
    if re.match(r"^(?:what is|what was|what'?s) an? ", words):
        return text
    prefix = _ASK.match(words)
    noun = _NOUN.fullmatch(words[prefix.end() :]) if prefix else None
    follow = _FOLLOW_UP.fullmatch(words)
    if not noun and not follow:
        return text
    context = [words, *(t.text.casefold() for t in reversed(history[-6:]))]
    if noun and noun["booking"] and any(_BOOKING_CONTEXT.search(s) for s in context):
        return "What is my booking reference?"
    direction = (follow[1] or follow[2]) if follow else noun["time"]
    if direction:
        vehicle = next((m[1] for s in context if (m := _VEHICLE.search(s))), None)
        if vehicle:
            verb = "arrive" if direction in {"arrival", "landing", "arrive", "land", "get in"} else "leave"
            return f"When does my {vehicle} {verb}?"
    return text


def _preference(turn: Turn, clock_requested: bool) -> bool:
    if turn.role != "user":
        return False
    words = turn.text.casefold().replace("’", "'")
    if not _PREFERENCE.match(words) or _ASSERTED.search(words):
        return False
    remainder, count = _LIMIT.subn("", words)
    return (count or clock_requested) and not _TIME_CLUE.search(remainder)


def _possible_id(turn: Turn) -> bool:
    text = turn.text.casefold()
    return any(not _OTHER_ID.search(text[: m.start()].rstrip()) for m in _IDENTIFIER.finditer(text))


def _resolve(text: str, history: Sequence[Turn], *, trusted_count: int) -> ReplyPlan | None:
    if any(t.role not in {"user", "assistant"} for t in history):
        return None
    if any(
        _ONGOING.search(t.text.casefold()) or _TASK.search(t.text.casefold())
        for t in history
        if t.role == "user"
    ):
        return None
    turn = ReplyTurn.parse(text)
    if _TASK.search(turn.words) or re.search(r"<\s*\|", turn.clean):
        return None
    protected = turn.protected(())
    if protected and protected.action not in {"unknown", "answer", "plain"}:
        return None
    pending = _pending_question(history)
    if _ACTION.search(pending) and re.match(r"^(?:yes|yeah|yep|okay|ok|sure|great|no)\b", turn.words):
        return None
    request = _standalone(turn.clean, history, pending)
    sources = tuple(
        replace(t, text=_SOURCE_PREFIX.sub("", t.text)) if _SOURCE_PREFIX.match(t.text) else t
        for i, t in enumerate(history)
        if i < trusted_count or t.role == "user"
    )
    query = _request_words(ReplyTurn.parse(request).words)
    if _schedule_field(query, history, strict=True) in {"departure", "arrival"}:
        sources = tuple(t for t in sources if not _preference(t, "time" in turn.words.split()))
        if any(_TIMETABLE.search(t.text.casefold()) for t in sources):
            return None
    if _REFERENCE.search(query) and any(_possible_id(t) for t in sources):
        return None
    plan = grounded_lookup(request, sources)
    if not plan:
        return None
    unverified = any(t.role == "assistant" for t in history[trusted_count:])
    reply = (
        "I can't verify that detail here."
        if unverified and not _OFFSET.fullmatch(query)
        else plan.direct_reply
    )
    return turn.plan("unknown", reply)


def engine_lookup(
    text: str,
    prior_turns: Sequence[Turn],
    *,
    verified_prefix: tuple[tuple[str, str], ...] = (),
) -> ReplyPlan | None:
    count = len(verified_prefix)
    if verified_prefix != tuple((turn.role, turn.text) for turn in prior_turns[:count]):
        raise ValueError("Verified prefix differs from committed history")
    return _resolve(text, prior_turns, trusted_count=count)


def transcript_lookup(text: str, prior_turns: Sequence[Turn]) -> ReplyPlan | None:
    return _resolve(text, prior_turns, trusted_count=len(prior_turns))
