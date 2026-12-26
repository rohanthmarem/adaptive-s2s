from __future__ import annotations

import re
from fractions import Fraction

from .reasoning_language import COUNTS, Sentence, vocabulary
from .reasoning_program import Program, require
from .reasoning_quantity import NUMBER, Quantity, Unit

_STATE = vocabulary("has had have contains holds owns are")
_OUT = vocabulary("give gives gave sell sold lose lost use used remove removed donate donated eat ate")
_IN = vocabulary(
    "get got find found buy buys bought receive received collect collected earn earned add "
    "added gain gained win won"
)
_LOCATIONS = vocabulary("box bag jar bin drawer shelf room basket tray container")
_PRONOUNS = {"she", "he", "they"}
_RESTRICTED = vocabulary(
    "doses pills drugs rounds weapons bullets shots tablets units hours days months years "
    "weeks times minutes seconds meters grams liters pounds euros cents dollars passwords"
)
_TOTAL = {("in", "all"), ("in", "total"), ("together",), ("altogether",)}


def _noun(plural: str) -> Unit:
    require(isinstance(plural, str) and plural not in _RESTRICTED, "unsupported_entity")
    if plural in COUNTS:
        require(COUNTS[plural].plural == plural, "plural")
        return COUNTS[plural]
    require(re.fullmatch(r"[a-z]{3,16}s", plural), "unknown_entity")
    return Unit("count", Fraction(1), plural[:-1], plural)


def _subject(tokens: tuple) -> str:
    if len(tokens) == 2 and tokens[0] == "the" and tokens[1] in _LOCATIONS:
        return "the " + tokens[1]
    require(len(tokens) == 1 and re.fullmatch("[a-z]{1,16}", tokens[0]), "subject")
    require(
        tokens[0]
        not in _STATE | _OUT | _IN | {"the", "a", "an", "if", "and", "then", "please", "do", "will", "how"},
        "subject",
    )
    return tokens[0]


def _events(s: Sentence, body: tuple, unit: Unit):
    facts = list(s.facts)
    segments = []
    last = 0
    for pos, token in enumerate(body):
        if not isinstance(token, int):
            continue
        q = facts[token]
        require(isinstance(q, Quantity) and q.value >= 0 and not q.value % 1, "story_count")
        pending = body[last:pos]
        while pending and pending[0] in (",", ".", "then", "and"):
            pending = pending[1:]
        segments.append(pending)
        last = pos + 1
        if q.unit == NUMBER:
            require(body[last : last + 1] == (unit.plural,), "unbound_noun")
            facts[token] = Quantity(q.value, unit)
            last += 1
    suffix = body[last:]
    require(len(segments) == len(facts), "query_amount")
    return tuple(facts), segments, tuple(t for t in suffix if t not in (".", ","))


def _initial(segment: tuple) -> str:
    require(segment and segment[-1] in _STATE, "missing_initial")
    owner = _subject(segment[:-1])
    require((owner == "there") == (segment[-1] == "are"), "ownership")
    return owner


def _result_scope(owner: str, query: tuple) -> None:
    if owner.startswith("the "):
        require(query[:3] == ("are", "left", "in") and _subject(query[3:]) == owner, "location")
    elif owner == "there":
        require(
            query in (("are", "left"), ("are", "there", "now"))
            or query[:2] == ("are", "there")
            and query[2:] in _TOTAL,
            "stock_query",
        )
    else:
        require(len(query) >= 3 and query[0] in ("does", "do") and query[2] == "have", "stock_query")
        require(query[1] == owner or query[1] in _PRONOUNS and owner not in {"i", "we"}, "query_owner")
        require(
            query[3:] in _TOTAL | {(), ("now",), ("left",), ("left", "now"), ("now", "left")}, "stock_query"
        )


def _two_owners(facts: tuple, owners: tuple, query: tuple, change: str) -> Program:
    require(len(set(owners)) == 2 and not set(owners) & _PRONOUNS and "there" not in owners, "owners")
    if change:
        require(len(query) == 5 and query[0] == "does" and query[2:4] == ("have", "than"), "direction")
        require({query[1], query[4]} == set(owners), "query_owner")
        a = owners.index(query[1])
        if change == "fewer":
            a = 1 - a
        return Program(facts, (a, 1 - a, "remaining"))
    if query[:3] == ("do", "they", "have"):
        remainder = query[3:]
    else:
        require(
            len(query) >= 5 and query[0] == "do" and query[2] == "and" and query[4] == "have", "sum_subject"
        )
        require({query[1], query[3]} == set(owners), "query_owner")
        remainder = query[5:]
    require(remainder in _TOTAL, "sum_scope")
    return Program(facts, (0, 1, "add"))


def story(s: Sentence) -> Program:
    require(not s.relation and s.tokens.count("how") == 1 and 2 <= len(s.facts) <= 6, "story_question")
    cut = s.tokens.index("how")
    body, question = s.tokens[:cut], s.tokens[cut:]
    require(
        question[:2] == ("how", "many") and len(question) >= 5 and all(isinstance(t, str) for t in question),
        "story_question",
    )
    change = question[2] if question[2] in ("more", "fewer") else ""
    unit = _noun(question[3 if change else 2])
    query = question[4 if change else 3 :]
    facts, events, suffix = _events(s, body, unit)
    owner = _initial(events[0])
    if len(facts) == 2 and events[1] in (("with",), ("of",), ("holding",)):
        require(
            not change and facts[0].unit.singular in _LOCATIONS | {"carton", "pack", "crate", "case", "box"},
            "group_type",
        )
        require(
            facts[1].unit == unit
            and (suffix in (("each",), ("apiece",)) or events[1] == ("of",) and not suffix),
            "group_rate",
        )
        _result_scope(owner, query)
        return Program(facts, (0, 1, "groups"))
    require(not suffix and all(q.unit == unit for q in facts), "story_units")
    if len(facts) == 2 and events[1] and events[1][-1] in _STATE:
        return _two_owners(facts, (owner, _initial(events[1])), query, change)
    require(not change, "comparison")
    _result_scope(owner, query)
    code = (0,)
    for i, segment in enumerate(events[1:], 1):
        particle = segment[-1] if segment and segment[-1] in ("another", "away") else ""
        if particle:
            segment = segment[:-1]
        require(segment and segment[-1] in _IN | _OUT, "event_direction")
        verb = segment[-1]
        if len(segment) > 1:
            actor = _subject(segment[:-1])
            if owner.startswith("the "):
                require(actor == "i" and verb in ("remove", "removed", "add", "added"), "location_change")
            else:
                require(
                    actor == owner or actor in _PRONOUNS and owner not in ("i", "we", "there"),
                    "changed_owner",
                )
        require(
            not particle or (particle == "another" and verb in _IN) or (particle == "away" and verb in _OUT),
            "event_particle",
        )
        code += (i, "add" if verb in _IN else "remaining")
    return Program(facts, code)
