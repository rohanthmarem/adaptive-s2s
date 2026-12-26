from __future__ import annotations

import itertools

from .reasoning_language import COUNTS, Sentence, vocabulary
from .reasoning_program import Program, require
from .reasoning_quantity import NUMBER, Quantity

_BUNDLES = vocabulary("bag basket bin box bundle carton case crate pack packet room row table tray shelf")
_LOSSES = vocabulary(
    "give gave sell sold lose lost spend spent use used remove removed donate donated eat ate"
)
_GAINS = vocabulary(
    "get got find found buy bought receive received earn earned collect collected add added "
    "gain gained win won"
)
_POSSESSION = vocabulary("have had has there")
_COVERAGE = vocabulary("enough cover room fit hold seat accommodate provide")
_VOCAB = (
    vocabulary(
        "if i we i've we've my our me us the a an and with of in for by on now then that it each "
        "per at left away there all do does would can could is are will be did how many much "
        "total altogether together remaining need needs require requires gets takes after apiece "
        "budget cost within holding seating places available"
    )
    | _LOSSES
    | _GAINS
    | _POSSESSION
    | _COVERAGE
    | {".", ",", "@"}
)


def _budget(s: Sentence, parts: list[tuple]) -> Program:
    require(len(s.facts) == 3 and not s.relation, "budget_arity")
    counts = [i for i, q in enumerate(s.facts) if q.unit.domain == "count"]
    require(len(counts) == 1, "price_units")
    item = counts[0]
    price = item + 1
    require(
        price < 3 and set(parts[price]) & {"at", "for"} and set(parts[price + 1]) & {"each", "apiece"},
        "unit_price",
    )
    limit = 3 - item - price
    require(s.facts[limit].unit.domain == s.facts[price].unit.domain == "money", "price_units")
    require("budget" in parts[limit] and set(s.tokens) & {"fit", "within"}, "budget_roles")
    return Program(s.facts, (item, price, "groups"), "le", (limit,))


def _supply(s: Sentence, parts: list[tuple]) -> Program:
    require(len(s.facts) in (3, 4), "group_arity")
    grouped, each, demand, *per = s.facts
    require(grouped.unit.singular in _BUNDLES and each.unit.domain == "count", "group_units")
    require(set(parts[1]) & {"of", "with", "holding", "seating"}, "bundle")
    require("of" in parts[1] or "each" in parts[2], "missing_rate")
    require(demand.unit.domain == "count" and set(parts[2]) & _COVERAGE, "quantity_demand")
    require(not set(s.tokens) & (_LOSSES | (_GAINS - {"got"})), "additional_transfer")
    facts = s.facts
    target = (2,)
    if per:
        link = parts[3]
        require(
            "each" in link
            and demand.unit.singular in link
            and set(link) & {"gets", "needs", "takes", "requires"},
            "recipient_link",
        )
        if per[0].unit == NUMBER:
            facts = (*facts[:3], Quantity(per[0].value, each.unit))
        require(facts[3].unit == each.unit and not facts[3].value % 1, "item_link")
        target = (2, 3, "groups")
    elif each.unit.singular == "seat" and demand.unit != each.unit:
        target = (2, "seats")
    return Program(facts, (0, 1, "groups"), "ge", target)


def _stock(s: Sentence, parts: list[tuple]) -> Program:
    require(set(parts[0]) & (_POSSESSION | {"i've", "we've"}), "missing_stock")
    require(all(q.unit == s.facts[0].unit and q.value >= 0 for q in s.facts), "stock_units")
    require(
        s.facts[0].unit.domain in ("money", "count", "volume", "mass", "length", "duration"), "stock_units"
    )
    require(not (set(s.tokens) & {"we", "we've", "us"} and set(s.tokens) & {"i", "i've", "me"}), "owner")
    code = (0,)
    stop = len(s.facts) - bool(s.relation)
    for i in range(1, stop):
        terms = [word for word in parts[i] if word in _GAINS | _LOSSES]
        require(len(terms) == 1, "transfer_direction")
        code += (i, "add" if terms[0] in _GAINS else "remaining")
    if s.relation:
        require("@" in parts[stop] and set(parts[stop]) & {"have", "that", "there", "it"}, "balance_request")
        require(parts[-1] in ((), ("left",), ("remaining",), ("in", "total")), "balance_scope")
        return Program(s.facts, code, s.relation, (stop,))
    require(stop >= 2 and "how" in parts[-1] and set(parts[-1]) & {"many", "much"}, "stock_request")
    if s.facts[0].unit.domain == "count":
        require(s.facts[0].unit.plural in parts[-1], "requested_unit")
    require(set(parts[-1]) & {"have", "left", "remaining"}, "stock_request")
    return Program(s.facts, code)


def ledger(s: Sentence) -> Program:
    require(all(isinstance(t, int) or t in _VOCAB or t in COUNTS for t in s.tokens), "ledger_vocabulary")
    require(2 <= len(s.facts) <= 8 and all(isinstance(q, Quantity) for q in s.facts), "ledger_facts")
    require(set(s.tokens) & {"will", "would", "could", "can", "is", "are", "do", "does", "how"}, "request")
    cuts = [-1] + [i for i, token in enumerate(s.tokens) if isinstance(token, int)] + [len(s.tokens)]
    parts = [s.tokens[a + 1 : b] for a, b in itertools.pairwise(cuts)]
    if "budget" in s.tokens:
        return _budget(s, parts)
    if set(s.tokens) & _COVERAGE:
        return _supply(s, parts)
    return _stock(s, parts)
