from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import pairwise

from .reasoning_language import COUNTS, Sentence, Token, vocabulary
from .reasoning_program import Program, require
from .reasoning_quantity import NUMBER, Quantity
from .reasoning_roles import Model, family
from .reasoning_timeline import ACTIVITIES

_BOUNDARIES = {"by": "ge", "before": "gt", "after": "lt"}
_IN = vocabulary(
    "add added adding find found gain gained buy buys bought got receive received earn earned "
    "collect collected win won pick include combine plus sum together gives"
)
_OUT = vocabulary(
    "use used spend spent sell sold selling give gave giving given pay paid lost lose remove removed "
    "donate donated donates eat ate subtract minus"
)
_MUL = vocabulary("times product multiply multiplied lots *")
_DIV = vocabulary("divided divide split shared /")
_SCALE = vocabulary("percent %")
_PER = vocabulary("each every apiece per")
_PRONOUNS = vocabulary("i we my our me us i'm we're i've we've")
_NAMES = vocabulary("amy andy ann cleo david ethan hana kay kim liam may paul")
_QUANTITY_WORDS = (
    _IN
    | _OUT
    | _MUL
    | _DIV
    | _PER
    | _SCALE
    | _PRONOUNS
    | vocabulary(
        "already owns owned own gave have has left remaining still before combined going carry "
        "comes buy buying paying spend purchased priced charged enough cost costs bill covers "
        "subtotal fit fits contain contains hold takes capacity brings bring can each how many "
        "do you all measured measures so far just added together put into now total "
        "sum difference in out altogether overall equal another away more additional extra "
        "available amongst between out giving amount quantity be would remain from take taking "
        "he she his her him end up make makes size place once to over by same just altogether"
        " here this begin cost money total altogether after buys buying costing pays"
    )
)
_TIME_WORDS = (
    ACTIVITIES
    | _PRONOUNS
    | vocabulary(
        "runs takes lasts finishes departs scheduled begins due timer rings ring alarm goes go off ends end now "
        "starts leave left leaving depart departing arriving arrives arrival arrive start begin ending available "
        "opens closes close during gap between from by before after to until till enough longer shorter long "
        "earlier early then plus followed finish finished done complete clear there spare last must free have "
        "need needs needed requires count room put set morning currently long full today whole thing departure "
        "squeeze fit fits take spend home reach make back at ready work works ready complete completed head "
        "over break spare us on need get gets up here it's there's we're available wraps wrap studying cleaning "
        "stretch reading shopping library store shop cafe practice rehearsal afternoon commute travel will run"
        " cycling opening closing going i'll we'll starts alarm school walk finish close studio store theater"
    )
)
_ENDPOINT = vocabulary("by before after to until till through")
_ARRIVAL = vocabulary(
    "finish finishes finished over complete done get reach arrive there ring rings end ends ready off back"
)
_TRAVEL = vocabulary(
    "travel traveling trip journey drive driving ride commute commuting walk walking run running"
)
_BUSY = vocabulary(
    "shift meeting lesson lecture appointment movie film call class session presentation rehearsal interview conference exam workshop test practice"
)
_ASK = vocabulary("is are will would can could do does did how what what's have")
_ASSIGN = vocabulary("had has owns owned got bought started")
_UNFINISHED = vocabulary(
    "a an my our if the and then but as at for from by into before after until than to with or plus minus times divided per of"
)
_AUXILIARIES = vocabulary("is are will would can could do does did")
_ARTICLES = vocabulary("a an the my our this")


def _scope(s: Sentence, slot: int) -> tuple[tuple[Token, ...], tuple[Token, ...]]:
    i = s.tokens.index(slot)
    left = s.tokens[:i]
    start = max((j + 1 for j, t in enumerate(left) if t == "." or isinstance(t, int)), default=0)
    right = s.tokens[i + 1 :]
    stop = next((j for j, t in enumerate(right) if t == "." or isinstance(t, int)), len(right))
    return left[start:], right[:stop]


def _relation(s: Sentence, roles: tuple[str, ...]) -> str:
    if s.relation:
        return s.relation
    if "start" in roles:
        before, _ = _scope(s, roles.index("end"))
        return _BOUNDARIES.get(before[-1], "ge") if before else "ge"
    if "target" not in roles:
        return ""
    if "rate" in roles and s.facts[roles.index("rate")].unit.domain == "money":
        return "le"
    return "ge"


def _units(s: Sentence, roles: tuple[str, ...]) -> Sentence:
    if "start" in roles:
        return s
    eligible = {"increase", "base", "decrease", "target", "rate"}
    units = {q.unit for q, r in zip(s.facts, roles, strict=True) if r in eligible and q.unit != NUMBER}
    if len(units) != 1 or next(iter(units)).domain != "count":
        return s
    unit = next(iter(units))
    facts = []
    for i, (q, r) in enumerate(zip(s.facts, roles, strict=True)):
        if q.unit == NUMBER and r in {"increase", "decrease", "target"}:
            require(not q.value % 1 and q.value >= 0, "partial_item")
            after = _scope(s, i)[1]
            require(
                not after
                or after[0] in {"more", "of", "away", "left", "remaining", "to", "in", "from", ",", "@"},
                "omitted_entity",
            )
            q = Quantity(q.value, unit)
        facts.append(q)
    return replace(s, facts=tuple(facts))


def compile_roles(s: Sentence, roles: tuple[str, ...]) -> Program:
    s = _units(s, roles)
    relation = _relation(s, roles)
    if "start" in roles:
        left = (roles.index("start"), roles.index("end"), "elapsed")
        demand = tuple(i for i, r in enumerate(roles) if r == "duration")
        return Program(s.facts, left, relation, demand + ("add",) * (len(demand) - 1))
    right = (roles.index("target"),) if "target" in roles else ()
    base = (roles.index("base"),) if "base" in roles else ()
    if "lots" in roles:
        lots = roles.index("lots")
        op = "multiply" if s.facts[lots].unit == NUMBER else "groups"
        product = (lots, roles.index("rate"), op)
        left = base + product + ("remaining",) if base else product
    elif "percent" in roles:
        left = (roles.index("percent"), *base, "percent")
    elif "divisor" in roles:
        left = base + (roles.index("divisor"), "divide")
    else:
        left = base
        for i, r in enumerate(roles):
            if r in ("increase", "decrease"):
                op = "add" if r == "increase" else "subtract" if "minus" in s.tokens else "remaining"
                left += (i, op)
    return Program(s.facts, left, relation, right)


def _question(s: Sentence):
    for i, t in enumerate(s.tokens):
        if t in _ASK and (
            i == 0
            or s.tokens[i - 1] in (",", ".")
            or s.tokens[i + 1 : i + 2] in (("i",), ("we",), ("that",), ("there",), ("it",), ("this",))
        ):
            return s.tokens[i:]
    return ()


def unsupported_scope(s: Sentence) -> bool:
    if family(s) == "time":
        return bool(
            set(_question(s)) & {"arrive", "reach", "make", "back"}
            and not set(s.tokens) & _TRAVEL
            and any(isinstance(q, Quantity) for q in s.facts)
        )
    if not any(q.unit.domain == "count" for q in s.facts):
        return False
    return any(
        t in ("fit", "fits")
        and s.tokens[i + 1 : i + 2] in (("in",), ("into",))
        and sum(isinstance(x, int) for x in s.tokens[:i]) >= 2
        for i, t in enumerate(s.tokens)
    )


def _comparison(s: Sentence, roles: tuple[str, ...]):
    if not s.relation:
        return
    target = "duration" if "start" in roles else "target"
    require(roles.count(target) == 1, "comparison_scope")
    pos = s.tokens.index("@")
    slot = roles.index(target)
    following = s.tokens[pos + 1 : pos + 2]
    prefix = s.tokens[:pos]
    require(following == (slot,) or (not following and prefix[-1:] == (slot,)), "comparison_attachment")
    if following:
        tail = _scope(s, slot)[1]
        require(not tail or tail[0] not in (_IN | _OUT | _SCALE | _DIV | _MUL | {"+"}), "target_expression")
        require(not tail or tail[0] not in _PER or "divisor" in roles, "target_rate")


def _timeline(s: Sentence, roles: tuple[str, ...], question):
    start, end = roles.index("start"), roles.index("end")
    demands = [i for i, r in enumerate(roles) if r == "duration"]
    require(all(s.facts[i].value > 0 for i in demands), "missing_duration")
    earlier, later = s.facts[start], s.facts[end]
    require(not (earlier.unmarked_minutes and later.minutes - earlier.minutes >= 720), "ambiguous_clock")
    before, _ = _scope(s, start)
    bound, after_end = _scope(s, end)
    require((not before or before[-1] not in _ENDPOINT) and "now" not in after_end[:1], "reversed_window")
    require(
        "it's" not in bound and bound[-2:] != ("it", "is") and "from" not in bound and "between" not in bound,
        "reversed_window",
    )
    require("now" not in bound[-2:] and "deadline" not in before, "reversed_window")
    anchors = {
        "at",
        "is",
        "it's",
        "from",
        "between",
        "now",
        "for",
        "runs",
        "starts",
        "until",
        "till",
        "and",
        "through",
        "to",
        "before",
        "after",
        "by",
    }
    require(before and before[-1] in anchors and bound and bound[-1] in anchors, "unbound_time")
    if before[-1] in {"from", "between"}:
        require(start < end and bound[-1] in {"to", "and", "until", "till", "through"}, "interval_direction")
    words = set(s.tokens)
    require(
        not words & {"later", "every", "each", "morning", "afternoon", "earlier", "behind", "ahead"},
        "clock_modifier",
    )
    require(not words & {"early"} or "enough" in question, "clock_modifier")
    require(not words & {"flight", "plane"}, "time_zone")
    require(not words & {"how", "what", "what's"}, "open_duration")
    if {"from", "between"} & set(before) and set(before) & _BUSY:
        require(
            s.relation and not set(question) & {"free", "have", "spare", "fit", "left"}, "occupied_window"
        )
    if set(before) & _BUSY and set(before) & {"starts", "begins"} and set(bound) & {"ends", "finishes"}:
        require(not set(question) & {"free", "have", "spare", "fit", "left", "enough"}, "occupied_window")
    travel_query = set(question) & {"home", "reach", "arrival", "arrive", "make", "back"} or (
        "there" in question and {"get", "go", "be"} & set(question)
    )
    if travel_query:
        require(words & _TRAVEL, "missing_journey")
        require(
            any(set(_scope(s, i)[0][-4:] + _scope(s, i)[1][:2]) & _TRAVEL for i in demands), "unbound_journey"
        )
        require(
            not (set(before) & _BUSY and set(before) & {"starts", "begins", "begin", "starting", "start"}),
            "occupied_start",
        )
    require(
        not words
        & (_DIV | _PER | _MUL | _SCALE | {"money", "price", "buy", "pay", "spendable", "donate", "away"}),
        "time_operator",
    )
    if len(demands) == 2:
        connector = set(_scope(s, demands[1])[0])
        require(connector & {"then", "plus", "followed"}, "sequence")
    if s.relation:
        require("@" in question and not words & {"after", "before", "by"}, "multiple_constraints")
        require(
            not set(question) & {"takes", "lasts", "need", "needs", "spend", "run", "practice"},
            "duration_or_gap",
        )
        return
    if bound[-1] in _BOUNDARIES:
        require(set(bound) & _ARRIVAL or set(question) & _ARRIVAL, "deadline_attachment")
        require(sum(t in _BOUNDARIES for t in s.tokens) == 1, "multiple_constraints")
        require(len(words & _BUSY) <= 1, "different_activities")
    else:
        require(not words & set(_BOUNDARIES), "unbound_deadline")
        numeric_gap = question[:2] in (
            ("is", "there"),
            ("do", "i"),
            ("do", "we"),
            ("will", "i"),
            ("will", "we"),
        ) and ("between" in question or "from" in question)
        require(
            numeric_gap
            or set(question) & {"fit", "fits", "room", "enough", "squeeze", "time", "spare", "break", "free"},
            "unasked_gap",
        )
        require(not travel_query, "unstated_route")
    for d in demands:
        prior, post = _scope(s, d)
        task = set(prior) & {
            "take",
            "takes",
            "need",
            "lasts",
            "runs",
            "spend",
            "for",
            "fit",
            "want",
            "plus",
            "then",
            "requires",
        }
        require(
            task
            or post[:1] in (("of",), ("between",), ("from",))
            or set(post[:1]) & (ACTIVITIES | {"timer", "alarm", "stretch"}),
            "unbound_duration",
        )


def _entities(s: Sentence, program: Program, roles: tuple[str, ...], question):
    names = {
        t
        for i, t in enumerate(s.tokens)
        if isinstance(t, str)
        and (t in _NAMES or (i == 0 and len(s.tokens) > 1 and s.tokens[1] in _ASSIGN and t not in _PRONOUNS))
    }
    require(len(names) <= 1 and not (names and set(s.tokens) & _PRONOUNS), "multiple_owners")
    if names:
        require(s.tokens[0] in names and s.tokens[1] in _ASSIGN, "owner")
    for i, t in enumerate(s.tokens):
        if t not in COUNTS:
            continue
        if t == "can" and s.tokens[i + 1 : i + 2] in (("i",), ("we",), ("you",)):
            continue
        if t == "friend" and s.tokens[i - 2 : i] == ("from", "a"):
            continue
        if t == "room" and s.tokens[i + 1 : i + 2] == ("for",):
            continue
        if i >= 2 and s.tokens[i - 2 : i] == ("how", "many"):
            continue
        if "lots" in roles and i and s.tokens[i - 1] in ("per", "each", "a", "every"):
            require(program.facts[roles.index("lots")].unit == COUNTS[t], "rate_entity")
            continue
        require(t == "person" and "divisor" in roles and i and s.tokens[i - 1] == "per", "extra_entity")
    if "how" in question and "many" in question:
        i = question.index("many")
        expected = program.facts[roles.index("rate") if "rate" in roles else roles.index("base")].unit
        require(
            i + 1 < len(question) and expected.domain == "count" and question[i + 1] == expected.plural,
            "requested_entity",
        )


def _quantity(s: Sentence, program: Program, roles: tuple[str, ...], question):
    words = set(s.tokens)
    _entities(s, program, roles, question)
    require(not ({"he", "she", "his", "her", "him"} & words and words & _PRONOUNS), "multiple_owners")
    require(
        not (words & {"i", "my", "me", "i'm", "i've"} and words & {"we", "our", "us", "we're", "we've"}),
        "multiple_owners",
    )
    require(
        not (
            "did" in question
            and set(question) & {"have", "own", "has"}
            and not set(question) & {"after", "left", "remaining", "now"}
        ),
        "tense",
    )
    require(not {"before", "after"} <= words, "timeline")
    require(
        not (
            "you" in question
            and words
            & {"buy", "pay", "give", "order", "send", "spend", "donate", "sell", "use", "book", "purchase"}
        ),
        "action_request",
    )
    require(not (s.relation and family(s) == "open"), "multiple_constraints")
    if not s.relation and "target" in roles:
        require("lots" in roles and "base" not in roles, "missing_comparison")
    if s.relation:
        require("@" in question, "unasked_comparison")
    else:
        require("target" in roles or question[0] in {"how", "what", "what's"}, "open_question")
    if "lots" in roles:
        rate = program.facts[roles.index("rate")]
        lots = program.facts[roles.index("lots")]
        if lots.unit == NUMBER:
            require(words & _MUL and not words & (_DIV | _SCALE | _PER | _OUT | _IN), "multiplier")
            return
        require(not words & (_MUL | _DIV | _SCALE | {"plus", "minus", "lost", "sold"}), "rate_scope")
        before, after = _scope(s, roles.index("rate"))
        require(
            set(before[-4:] + after[:3]) & (_PER | {"holds", "holding", "contains", "fits", "of"}),
            "unbound_rate",
        )
        if rate.unit.domain == "money":
            require(words & _PER, "price_rate")
            require(
                not words & {"sold", "sell", "selling", "earn", "earned", "receive", "received"},
                "price_direction",
            )
            if "cover" in words and "target" in roles:
                require(
                    s.tokens.index(roles.index("lots")) > s.tokens.index("cover")
                    or s.tokens.index(roles.index("target")) > s.tokens.index(roles.index("lots")),
                    "budget_subject",
                )
            if program.relation and not s.relation:
                require(
                    words & {"budget", "afford", "cover", "enough", "buy", "purchase", "pay", "within"},
                    "affordability",
                )
            if "base" in roles:
                require(
                    words & {"buy", "bought", "buying", "pay", "paid", "spend", "spent"}
                    and set(question) & {"left", "remain", "remaining"},
                    "group_debit",
                )
        else:
            require("base" not in roles and rate.unit != lots.unit, "container")
            if program.relation and not s.relation:
                require(words & {"enough", "fit", "fits", "room", "suffice", "hold"}, "capacity")
        return
    if "percent" in roles:
        require(
            _scope(s, roles.index("percent"))[1][:2] in (("percent", "of"), ("%", "of"))
            and not words & (_DIV | _MUL | _OUT | _IN | _PER),
            "percentage",
        )
        return
    if "divisor" in roles:
        require(words & _DIV and not words & (_MUL | _SCALE | _OUT | _IN), "division")
        require(
            words & {"divided", "equally", "evenly", "identical"}
            and s.facts[roles.index("divisor")].value > 0,
            "split",
        )
        return
    require(
        not words & (_MUL | _DIV | _SCALE | _PER | {"*", "+", "-", "difference", "lots"}), "operator_scope"
    )
    changes = Counter(r for r in roles if r in ("increase", "decrease"))
    signals = Counter()
    for i, t in enumerate(s.tokens):
        if t == "gives":
            require(s.tokens[i + 1 : i + 2] in (("me",), ("us",)), "transfer_direction")
        if t in ("gave", "give", "giving"):
            require(s.tokens[i + 1 : i + 2] not in (("me",), ("us",)), "transfer_direction")
        if t == "got" and i and s.tokens[i - 1] in ("i've", "we've", "already"):
            continue
        if t in _IN | _OUT:
            signals["increase" if t in _IN else "decrease"] += 1
        if t == "get" and "more" in s.tokens[i + 1 : i + 4]:
            signals["increase"] += 1
        if t in ("take", "taking") and ("from" in s.tokens[i + 1 :] or "out" in s.tokens[i + 1 :]):
            signals["decrease"] += 1
    require(changes == signals, "operator_count")
    for i, r in enumerate(roles):
        if r in changes:
            before, after = _scope(s, i)
            allowed = _IN | {"get"} if r == "increase" else _OUT | {"take", "taking"}
            require(
                set(before[-4:] + after[:2]) & allowed
                or r == "increase"
                and set(s.tokens) & {"combine", "sum"},
                "operator_binding",
            )
    if "decrease" in roles and "minus" not in words:
        require(
            set(question) & {"have", "remain", "remains", "left", "remaining", "remainder", "now", "still"},
            "balance_query",
        )
    if len(roles) > 3:
        require(roles[0] == "base" and roles[-1] == "target", "sequence")


def verify(s: Sentence, program: Program, roles: tuple[str, ...], model: Model):
    question = _question(s)
    require(question, "question")
    require(s.tokens[-1] not in _UNFINISHED, "unfinished")
    for left, right in pairwise(s.tokens):
        require(not (left in _AUXILIARIES and right in _AUXILIARIES), "nested_request")
        require(not (left in _ARTICLES and right in _ARTICLES), "unbound_article")
        require(not (left in _UNFINISHED and right == "."), "unfinished")
    time = "start" in roles
    allowed = (model.words - _NAMES) | (_TIME_WORDS if time else _QUANTITY_WORDS | COUNTS.keys())
    if not time:
        allowed = allowed | {q.unit.plural for q in s.facts if q.unit.domain == "count"}
    if (
        not time
        and len(s.tokens) >= 2
        and isinstance(s.tokens[0], str)
        and s.tokens[1] in _ASSIGN
        and s.tokens[0].isalpha()
    ):
        allowed = allowed | {s.tokens[0]}
    require(all(isinstance(t, int) or t in allowed for t in s.tokens), "unbound_words")
    require(
        not set(s.tokens) & {"say", "said", "tell", "quote", "ask", "repeat", "recall", "translate", "write"},
        "metalinguistic",
    )
    require(not unsupported_scope(s), "unsupported_scope")
    require(
        not any(
            t in {"also", "either", "both", "another", "again", "extra", "additional", "instead", "besides"}
            for t in s.tokens
        ),
        "extra_constraint",
    )
    _comparison(s, roles)
    if time:
        _timeline(s, roles, question)
    else:
        _quantity(s, program, roles, question)
