from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .reasoning_quantity import NUMBER, Quantity, Unit, Unsupported, Words

_COUNTS = {
    word: Unit("count", Fraction(1), word[:-1], word)
    for word in (
        "tickets",
        "seats",
        "chairs",
        "spots",
        "cards",
        "books",
        "pens",
        "pencils",
        "mugs",
        "shirts",
        "cookies",
        "cans",
        "bottles",
        "apples",
        "guests",
        "items",
        "stickers",
        "plates",
    )
}
_COUNTS["people"] = Unit("count", Fraction(1), "person", "people")
_COUNTS.update({u.singular: u for u in _COUNTS.values()})
_PEOPLE = {_COUNTS["people"], _COUNTS["guests"]}
PACKAGES = ("packs", "boxes", "sets", "bags", "cartons", "cases", "bundles", "packets")
_RECIPIENTS = {
    "friends": "friend",
    "kids": "kid",
    "children": "child",
    "people": "person",
    "groups": "group",
    "teams": "team",
}


def amount(words: Words) -> Quantity:
    q = words.quantity()
    if q.unit != NUMBER or words.first not in _COUNTS:
        return q
    if q.value % 1:
        raise Unsupported
    return Quantity(q.value, _COUNTS[words.word()])


def group_count(words: Words) -> Fraction:
    count = words.number()
    if count < 1 or count % 1:
        raise Unsupported
    return count


@dataclass(frozen=True)
class Balance:
    initial: Quantity
    verb: str
    changes: tuple[Quantity, ...]

    def evaluate(self) -> Quantity:
        if self.initial.unit == NUMBER or (self.verb == "spend" and self.initial.unit.domain != "money"):
            raise Unsupported
        unit = min((q.unit for q in (self.initial, *self.changes)), key=lambda unit: unit.scale)
        delta = sum(q.in_unit(unit) for q in self.changes)
        value = self.initial.in_unit(unit) + (delta if self.verb == "add" else -delta)
        if value < 0:
            raise Unsupported
        return Quantity(value, unit)


def balance(words: Words, initial: Quantity) -> Balance:
    verb = words.need("spend", "use", "add", "give away", "sell")
    if initial.unit in _PEOPLE or (verb == "sell" and initial.unit.domain != "count"):
        raise Unsupported
    changes = [amount(words)]
    while words.take("and then", "then"):
        words.take(verb)
        changes.append(amount(words))
    return Balance(initial, verb, tuple(changes))


def required_amount(words: Words, initial: Quantity) -> Quantity:
    required = amount(words)
    if required.unit == NUMBER and initial.unit.domain == "count" and not required.value % 1:
        return Quantity(required.value, initial.unit)
    return required


def requirement(words: Words, initial: Quantity, owner: str) -> Quantity:
    required = required_amount(words, initial)
    words.take(".", ",")
    words.need(f"do {owner} have enough", f"will {owner} have enough", "is that enough", "are there enough")
    return required


@dataclass(frozen=True)
class Repeated:
    container: str
    count: Fraction
    each: Quantity

    def evaluate(self) -> Quantity:
        return Quantity(self.count * self.each.value, self.each.unit)


@dataclass(frozen=True)
class Share:
    total: Quantity
    recipients: str
    count: Fraction

    def evaluate(self) -> Quantity:
        per_person = self.total.value / self.count
        if per_person % 1:
            raise Unsupported
        return Quantity(per_person, self.total.unit)


def share(words: Words, conditional: bool) -> Share:
    total = amount(words)
    if total.unit.domain != "count" or total.unit in _PEOPLE:
        raise Unsupported
    words.need("equally", "evenly")
    words.need("among", "between", "amongst")
    count = group_count(words)
    recipients = words.need(*_RECIPIENTS)
    words.take(",")
    words.need("does each" if conditional else "so each")
    words.need(_RECIPIENTS[recipients])
    words.need("get" if conditional else "gets")
    return Share(total, recipients, count)


def packages(words: Words, count: Fraction) -> Repeated:
    if count < 1 or count % 1:
        raise Unsupported
    container = words.need(*PACKAGES)
    words.need("of")
    words.need("flour", "rice", "sugar", "coffee", "beans", "pasta", "salt", "water", "milk", "juice", "tea")
    words.need("at", "weighing", "containing")
    each = words.quantity()
    if each.unit.domain not in ("volume", "mass") or each.value <= 0:
        raise Unsupported
    words.need("each", "apiece")
    words.take(".", ",")
    words.need("is that", "is it")
    return Repeated(container, count, each)


def capacity(words: Words) -> tuple[Repeated, Quantity]:
    count = group_count(words)
    container = words.need("tables", "rows", "boxes", "crates", "bins", "trays", "shelves")
    seating = container in ("tables", "rows")
    if seating:
        words.need("seating", "that seat")
    else:
        words.need("holding", "that hold")
    each = amount(words)
    if each.value < 1 or each.value % 1:
        raise Unsupported
    words.need("each", "apiece")
    words.need("fit", "hold", "accommodate", "seat" if seating else "contain")
    words.take("all")
    required = amount(words)
    if required.unit.domain != "count" or seating != (required.unit in _PEOPLE):
        raise Unsupported
    if each.unit == NUMBER or (seating and each.unit in _PEOPLE):
        each = Quantity(each.value, required.unit)
    return Repeated(container, count, each), required


def supplies(words: Words, *, give: bool = False) -> tuple[Repeated, Quantity]:
    count = group_count(words)
    container = words.need(*PACKAGES)
    words.need("of")
    each = amount(words)
    if each.unit.domain != "count" or each.value < 1 or each.unit in _PEOPLE:
        raise Unsupported
    words.take("each", "apiece")
    if give:
        words.need("give me", "give us", "provide")
    words.need("enough for")
    return Repeated(container, count, each), amount(words)
