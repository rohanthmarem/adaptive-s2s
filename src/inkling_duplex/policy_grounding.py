from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from .policy import ReplyPlan, ReplyTurn
from .policy_planner import _PREAMBLE

if TYPE_CHECKING:
    from .llm import Turn


_REQUEST = re.compile(r"^(?:(?:can|could|would|will) you (?:please )?(?:tell|remind) me |do you know )")
_QUALIFIED = re.compile(
    r"\b(?:if|unless|given|assuming|suppose|imagine|and|or|except|than|instead|versus|quote|"
    r"verbatim|say|says|according|example|story|passage|article|policy|manual|text|translate|normally|"
    r"generally|typically|usually|default|standard|should|could|would|mean|explain|difference|"
    r"exactly|only|answer|repeat|reply|respond|write|choose|suggest|recommend|please|from my)\b"
)
_TRAVEL = re.compile(
    r"\b(?:bus|flight|train|shuttle|plane|boarding|board|departs?|departing|leaves?|flying)\b"
)
_EVENT = re.compile(
    r"\b(?:delivery|parcel|order|appointment|meeting|event|reservation|tour|workshop|session)\b"
)
_VENUE = re.compile(r"\b(?:garage|shop|store|office|library|cafe|restaurant|building|clinic|gym|museum)\b")
_SERVICE = re.compile(r"\b(?:service|api|server|app|proxy|container|database|process|daemon)\b")
_NETWORK_STANDARD = re.compile(r"\b(?:https?|ssh|dns|smtp|imap|ftp|tcp|udp|protocol)\b")
_OFFSET = re.compile(r"how (?:far|many hours) (?:ahead|behind) is (?:[a-z]+ ){1,5}(?:right )?now")
_REFERENCE = re.compile(r"\b(?:of|from|relative|compared|to|with|utc|gmt|here)\b")
_IDENTIFIERS = {
    "password": r"password",
    "passcode": r"passcode|pin|access code|door code",
    "tracking": r"tracking (?:id|number)",
    "booking": r"booking (?:reference|number)|confirmation (?:number|code)|reservation number",
}
_ASSIGNED = {
    **_IDENTIFIERS,
    "room": r"room(?: number)?",
    "seat": r"seat(?: number)?",
}
_DIRECT_LOOKUPS = {
    field: re.compile(
        rf"(?:what is |which )?(?:the|our|my|this|your) (?:[\w'-]+ ){{0,5}}(?:{pattern})"
        r"(?: here| again| (?:for|on|at) .+)?"
    )
    for field, pattern in _ASSIGNED.items()
}
_EVIDENCE = {
    **_IDENTIFIERS,
    "zone": r"utc|gmt|[epmc][ds]t|(?:local|[a-z]+) time|based in|calling from|i live in",
    "gate": r"gate|board(?:s|ing)? (?:at|from)",
    "platform": r"(?:platform|track)(?! (?:sign|display|announcement))",
    "room": r"room|(?:meeting|session|workshop|review|class) (?:is |meets )?in|meets? in|hall|suite",
    "seat": r"seat",
    "desk": r"desk",
    "port": r"port|listen(?:s|ing)? on|bound to|localhost",
    "open": r"opens?|opening|open from",
    "close": r"clos(?:e|es|ing)|shuts?|until|open from .+ to",
    "arrival": r"arriv(?:e|es|ing|al)|delivery|delivered|due",
    "departure": r"leav(?:e|es|ing)|depart(?:s|ing|ure)?",
    "start": r"starts?|begins?|kicks? off|(?:scheduled|booked|set) for|(?:appointment|meeting|event|tour) (?:is )?at",
}
_SOURCE = {field: re.compile(rf"\b(?:{pattern})\b") for field, pattern in _EVIDENCE.items()}
_SHORT_VALUE = re.compile(
    r"(?:(?:it'?s|it is|that'?s) )?(?:(?:at|in|on) )?(?:[a-z]?\d+(?::\d\d)?[a-z]?|one|two|three|four|five|six|"
    r"seven|eight|nine|ten|eleven|twelve|noon|midnight)(?: [ap]m| (?:in the |this )(?:morning|afternoon|evening))?"
)
_ABSENT = re.compile(
    r"\b(?:no|not|never|nobody|nothing|unknown|undecided|unassigned|missing|blank|empty|unconfirmed|"
    r"unavailable|unspecified|tbd|pending|to be (?:confirmed|assigned)|"
    r"(?:is|are|was|were|has|have|had|do|does|did|ca|wo|could|would)n'?t)\b"
)
_UNCERTAIN = re.compile(
    r"\b(?:guess(?:ing)?|probably|perhaps|maybe|possibly|might|could be|i think|i suppose|likely|not sure)\b"
)
_GUESS_PREFIX = re.compile(
    r"^(?:(?:this is|it'?s|i'?m|i am|i|it is) )?(?:just |only )?(?:a |my )?"
    r"(?:guess(?:ing)?|not sure|think|suppose|probably|maybe|perhaps|possibly)(?: here)?$"
)
_BOOKING_CONTEXT = re.compile(
    r"\b(?:reservations?|booked|booking|book (?:it|that|me|you|the|a)|tickets?|reserved)\b"
)
_BOOKING_REQUEST = re.compile(
    r"(?:(?:what is|what'?s) (?:the|my|our) |"
    r"(?:is there|do you have|(?:may|can|could) i (?:also )?(?:get|have)|i (?:will )?(?:just |also )?need|"
    r"(?:can|could) you (?:please )?(?:provide me with|get me)) (?:the |my |a |our )?)"
    r"(?:(?:booking|reservation|confirmation) )?reference(?: number| code)?"
    r"(?: (?:for|on) (?:that|the|my|our|this) (?:reservation|booking|tickets?|train)| with that)?"
    r"(?: please| as well)?"
)
_OPAQUE_ANSWER = re.compile(
    r"^(?:(?:it'?s|it is|that'?s|that'?ll be|here'?s|here is|(?:the |your )?(?:number )?is)\s*:?\s+)?"
    r"(?=[a-z0-9]*\d)(?=[a-z0-9]*[a-z])[a-z0-9]{4,}$"
)
_REFERENCE_VALUE = re.compile(
    r"(?:(?:\b(?:reference|ref|confirmation)\b(?: [a-z]+){0,6}?|^(?:the |your |my )?number)"
    r"\s*(?:\bis\b|:)\s*:?|\bthat'?ll be|\b(?:reference|ref)(?: number| code)?(?= [a-z0-9]*\d))"
    r"\s+[a-z0-9]{4,}\b"
)
_MODIFIER = re.compile(r" (?:of|to|per|for) ")
_OUT_OF_SCOPE = re.compile(
    r"\b(?:best|worst|safest|cheapest|strongest|weakest|longest|shortest|largest|smallest|ideal|"
    r"recommended|minimum|maximum|average|common|fictional|exercise|riddle|puzzle|quiz|"
    r"in (?:the|this|that) (?:game|book|scene|film|script)|"
    r"just|briefly|hint|(?:one|two|three|\d+) (?:words?|sentences?|lines?|digits?)|"
    r"in (?:english|french|german|italian|spanish|portuguese|chinese|japanese|hindi|korean|arabic))\b"
)
_ASSIGNMENT = re.compile(
    r"\b(?:assigned|allocated|reserved|booked|review|interview|class|conference|seminar|exam|lesson|training|hotel)\b"
)
_ONGOING = re.compile(
    r"\b(?:from now on|always (?:answer|reply|speak|respond)|for the rest of|every answer)\b"
)
_ROUTE = re.compile(r"\b(?:(?:flight|train|bus|route) ((?:[a-z]{1,3} ?)?\d+)|([a-z]{2,3}\d{2,5}))\b")
_COST = re.compile(r"\b(?:price|cost|rate|fee|fare|tax|charge|per night|how much)\b")
_VEHICLE = re.compile(r"\b(?:flights?|airlines?|plane|train|bus|shuttle|airport|layovers?|itinerary)\b")
_ENTERTAINMENT = re.compile(r"\b(?:concert|show|performance|game|match|movie|screening)\b")
_OFFER = re.compile(r"[$£€]\d|\b(?:fare|costs?|dollars?|euros?|pounds?|layovers?)\b")
_ACKNOWLEDGEMENT = re.compile(r"^(?:okay|ok|thanks|thank you|got it|i see|all right)[,.!] +", re.IGNORECASE)
_GENERAL = re.compile(r"^(?:when|(?:at )?what time) (?:is|does|will) an? ")
_TIME_NOUN = re.compile(r"\btime(?:$| (?:for|of|on|to|at|in)\b)")
_TIME_MODAL = re.compile(r"^((?:at )?what time|when) would ")
_HYPOTHETICAL = re.compile(r"\b(?:either|scenario|hypothetical|hypothetically|supposing|imagine)\b")
_SCHEDULE = re.compile(
    r"^(?:(?:at )?what time|when|what is (?:the|my|our) .*(?:arrival|departure|start|time)|"
    r"(?:arrival|departure) time)\b(?! (?:did|was|were|have|had)\b)"
)
_ARRIVAL = re.compile(r"\b(?:arriv(?:e|es|ing|al)|land(?:s|ing)?|reach|gets? (?:there|in)|come to)\b")
_DEPARTURE = re.compile(r"\b(?:leav(?:e|es|ing)|depart(?:s|ing|ure)?|tak(?:e|es|ing) off)\b")
_CLOCK = re.compile(
    r"\b(?:\d{1,2}:\d\d(?:[ap]m)?|\d{1,2} ?[ap]m|noon|midnight|o'clock|"
    r"(?:at|around|about|by) (?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:[01]?\d|2[0-3])(?!:))|"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve) [ap]m)\b"
)
_COMPACT_CLOCK = re.compile(r"\b(at|around|about|by|from|to) ([01]\d|2[0-3])([0-5]\d)\b")
_ENVIRONMENTS = {
    "dev": ("dev", "development", "local", "localhost"),
    "test": ("test", "testing"),
    "preview": ("preview",),
    "stage": ("stage", "staging"),
    "prod": ("prod", "production"),
}


def _field(query: str) -> str | None:
    if _OFFSET.fullmatch(query) and not _REFERENCE.search(query):
        return "zone"
    for name, pattern in _DIRECT_LOOKUPS.items():
        if pattern.fullmatch(query):
            return name
    if location := re.fullmatch(r"(?:which|what) (gate|platform|track|desk|room|seat|port) (.+)", query):
        name, rest = location.groups()
        if name in {"gate", "platform", "track"}:
            if _TRAVEL.search(rest) and re.search(
                r"\b(?:leaves?|board|boarding|depart|departing|assigned)\b| (?:on|at|from)$", rest
            ):
                return "platform" if name == "track" else name
        elif name == "port":
            if (
                _SERVICE.search(rest)
                and not _NETWORK_STANDARD.search(rest)
                and re.search(r"\b(?:bound|listen|listening|running|deployed)\b", rest)
            ):
                return name
        elif re.search(r"\b(?:assigned|booked|reserved|allocated)\b| (?:in|on|at)$", rest):
            return name
    if re.match(r"^(?:when|what time) (?:does|is|are|do|will) ", query):
        if _VENUE.search(query):
            if re.search(r"\b(?:shut|close)\b", query):
                return "close"
            if re.search(r"\bopen\b", query):
                return "open"
        if _EVENT.search(query) or _TRAVEL.search(query):
            if re.search(r"\b(?:arrive|arriving|delivered|due)\b", query):
                return "arrival"
            if re.search(r"\b(?:depart|leave|departing|leaving)\b", query):
                return "departure"
            if not re.search(r"\b(?:end|finish|last|over|until)\b", query):
                return "start"
    return None


def _environments(words: str) -> set[str]:
    tokens = set(words.split())
    return {name for name, aliases in _ENVIRONMENTS.items() if not tokens.isdisjoint(aliases)}


def _different_entity(field: str, query: str, source: str) -> bool:
    if field == "port":
        wanted, supplied = _environments(query), _environments(source)
        return bool(wanted and supplied and wanted.isdisjoint(supplied))
    if field in {"gate", "platform", "seat", "arrival", "departure"}:
        wanted, supplied = (
            {(a or b).replace(" ", "") for a, b in _ROUTE.findall(s)} for s in (query, source)
        )
        return bool(wanted and supplied and wanted.isdisjoint(supplied))
    return False


def _request_words(words: str) -> str:
    return re.sub(r"^what'?s ", "what is ", _REQUEST.sub("", words))


def _evidence_units(history: Sequence[Turn]) -> Iterator[Turn]:
    for turn in history:
        if turn.role != "assistant" or not _UNCERTAIN.search(turn.text.casefold()):
            yield turn
            continue
        speculation = False
        for sentence in re.split(r"(?<=[.?!;])\s+", turn.text):
            words = ReplyTurn.parse(sentence).words
            if _GUESS_PREFIX.fullmatch(words):
                speculation = True
                continue
            if not speculation and not _UNCERTAIN.search(words):
                yield replace(turn, text=sentence)
            speculation = False


def _possible_reference(words: str) -> bool:
    if _OPAQUE_ANSWER.fullmatch(words):
        return True
    for match in _REFERENCE_VALUE.finditer(words):
        prefix = " ".join(words[: match.start()].split()[-2:])
        if not _ABSENT.search(prefix) and not _ABSENT.search(match[0]):
            return True
    return False


def _local_place(query: str, history: Sequence[Turn]) -> bool:
    if re.search(r"\b(?:i|me|my|our|we|us|here|today|tomorrow|tonight)\b", query):
        return True
    subjects = [query]
    if re.search(r"\b(?:it|that|this)\b", query):
        subjects.extend(t.text.casefold() for t in history[-6:])
    return any(pattern.search(text) for text in subjects for pattern in (_TRAVEL, _EVENT, _ASSIGNMENT))


def _defer_to_history(field: str, query: str, turn: Turn, *, local: bool) -> bool:
    if turn.role not in ("user", "assistant"):
        return True
    prior = ReplyTurn.parse(turn.text).words
    if turn.role == "user" and _ONGOING.search(prior):
        return True
    if turn.role == "assistant" and _UNCERTAIN.search(prior):
        return False
    for part in re.split(r"(?<=[.,?!;])\s+|\bbut\b", turn.text, flags=re.IGNORECASE):
        words = ReplyTurn.parse(part).words
        if _request_words(words) == query:
            continue
        if local and field == "booking" and _possible_reference(words):
            return True
        if _ABSENT.search(words) or _different_entity(field, query, words):
            continue
        if part.rstrip().endswith("?"):
            continue
        if local:
            if field == "booking" and re.search(r"\b(?:reference|ref)\b", words):
                return True
            if field == "arrival" and _ARRIVAL.search(words) and _CLOCK.search(words):
                return True
        if _SOURCE[field].search(words) or _SHORT_VALUE.fullmatch(words):
            return True
    return False


def _schedule_field(query: str, history: Sequence[Turn], *, strict: bool) -> str | None:
    if not _SCHEDULE.match(query):
        return None
    if strict and query.startswith("what is ") and not _TIME_NOUN.search(query):
        return None
    refers_back = re.search(r"\b(?:it|we|i|us|arrival|departure)\b", query) or (
        strict and re.search(r"\b(?:this|that) (?:arrive|depart|leave|land|reach|get)\b", query)
    )
    if _VEHICLE.search(query) or (
        refers_back and any(_VEHICLE.search(t.text.casefold()) for t in history[-6:])
    ):
        if _ARRIVAL.search(query):
            return "arrival"
        if _DEPARTURE.search(query):
            return "departure"
    if re.search(r"\b(?:starts?|begins?)\b", query) and (
        _EVENT.search(query)
        or _ENTERTAINMENT.search(query)
        or (
            "it" in query.split()
            and any(
                _EVENT.search(t.text.casefold()) or _ENTERTAINMENT.search(t.text.casefold())
                for t in history[-6:]
            )
        )
    ):
        return "start"
    return None


def _possible_time(field: str, history: Sequence[Turn], *, query: str) -> bool:
    other = {"arrival": _DEPARTURE, "departure": _ARRIVAL}.get(field)
    duration = any(re.search(r"\b(?:hours?|minutes?)\b", t.text, re.IGNORECASE) for t in history)
    for turn in history:
        if turn.role == "assistant" and _UNCERTAIN.search(turn.text.casefold()):
            continue
        for clause in re.split(r"(?<=[.?!;])\s+", turn.text.casefold()):
            if query:
                if _different_entity(field, query, clause):
                    continue
                clause = _COMPACT_CLOCK.sub(r"\1 \2:\3", clause)
            clocks = list(_CLOCK.finditer(clause))
            if (
                field == "arrival"
                and len(clocks) == 1
                and not duration
                and turn.role == "assistant"
                and _VEHICLE.search(clause)
                and _OFFER.search(clause)
                and not _ARRIVAL.search(clause)
            ):
                continue
            start = 0
            for clock in clocks:
                if duration or not other or not other.search(clause, start, clock.start()):
                    return True
                start = clock.end()
    return False


def _lookup(
    text: str, history: Sequence[Turn], *, version: Literal["contextual", "schedule", "strict", "grounded"]
) -> ReplyPlan | None:
    schedules = version != "contextual"
    strict = version in ("strict", "grounded")
    local = version == "grounded"
    turn = ReplyTurn.parse(text)
    clean = _PREAMBLE.sub("", turn.clean)
    if schedules:
        clean = _ACKNOWLEDGEMENT.sub("", clean)
    if local:
        clean = re.sub(r"^(?:great|thanks|thank you)[,.!]?\s+", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r", please([.?!]?)$", r" please\1", clean, flags=re.IGNORECASE)
    if re.search(r"""[.,;!?]\s|["“”]|\s['‘]|<\s*\|""", clean):
        return None
    request = ReplyTurn.parse(clean)
    protected = request.protected(())
    if protected and protected.action not in {"unknown", "answer", "plain"}:
        return None
    query = _request_words(request.words)
    time_field = None
    if schedules:
        query = query.removeprefix("and ")
        time_field = _schedule_field(query, history, strict=strict)
        if strict:
            if _HYPOTHETICAL.search(query):
                return None
            if time_field:
                query = _TIME_MODAL.sub(r"\1 will ", query)
        if _COST.search(query) or _GENERAL.search(query):
            return None
    if (
        local
        and _BOOKING_REQUEST.fullmatch(request.words)
        and (
            _BOOKING_CONTEXT.search(query)
            or any(_BOOKING_CONTEXT.search(t.text.casefold()) for t in history[-6:])
        )
    ):
        field = "booking"
    else:
        if (
            not time_field
            and query == request.words
            and not query.startswith(("what ", "which ", "how ", "when "))
        ):
            return None
        if _QUALIFIED.search(query) or (local and _OUT_OF_SCOPE.search(query)):
            return None
        if not (field := time_field or _field(query)):
            return None
        if local and field in _ASSIGNED and _DIRECT_LOOKUPS[field].fullmatch(query):
            head = _MODIFIER.split(query, maxsplit=1)[0]
            if not _DIRECT_LOOKUPS[field].fullmatch(head):
                return None
        elif local and field in {"room", "seat", "desk"} and not _local_place(query, history):
            return None
    if local:
        history = tuple(_evidence_units(history))
    if any(_defer_to_history(field, query, prior, local=local) for prior in history):
        return None
    if (
        schedules
        and field in {"arrival", "departure", "start"}
        and (
            _CLOCK.search(query)
            or (local and _COMPACT_CLOCK.search(query))
            or _possible_time(field, history, query=query if local else "")
        )
    ):
        return None
    reply = (
        "I'd need a reference time zone to compare." if field == "zone" else "I don't have that detail here."
    )
    return turn.plan("unknown", reply)


def grounded_lookup(text: str, history: Sequence[Turn] = ()) -> ReplyPlan | None:
    return _lookup(text, history, version="grounded")
