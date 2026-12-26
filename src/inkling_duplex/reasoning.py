from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from .reasoning_clock import (
    Deadline,
    Interval,
    Offset,
    activity_window,
    fit_in_window,
    gap_scope,
    offset,
    schedule,
    time_range,
)
from .reasoning_inventory import (
    PACKAGES,
    Balance,
    Repeated,
    Share,
    amount,
    balance,
    capacity,
    packages,
    required_amount,
    requirement,
    share,
    supplies,
)
from .reasoning_quantity import NUMBER, Quantity, Unit, Unsupported, Words
from .reasoning_semantic import analyze


@dataclass(frozen=True)
class ReasoningPlan:
    action: Literal["answer", "clarify"]
    direct_reply: str
    domain: str


_RELATIONS = {
    "less than or equal to": operator.le,
    "greater than or equal to": operator.ge,
    "at least": operator.ge,
    "enough to cover": operator.ge,
    "no less than": operator.ge,
    "at most": operator.le,
    "no more than": operator.le,
    "more than": operator.gt,
    "greater than": operator.gt,
    "bigger than": operator.gt,
    "larger than": operator.gt,
    "over": operator.gt,
    "less than": operator.lt,
    "smaller than": operator.lt,
    "under": operator.lt,
    "fewer than": operator.lt,
    "exactly": operator.eq,
    "equal to": operator.eq,
    "equal": operator.eq,
    "the same as": operator.eq,
}
_DIMENSIONS = {
    "as long as": (operator.eq, {"duration", "length"}),
    "longer than": (operator.gt, {"duration", "length"}),
    "shorter than": (operator.lt, {"duration", "length"}),
    "heavier than": (operator.gt, {"mass"}),
    "lighter than": (operator.lt, {"mass"}),
}
_OPERATORS = {
    "plus": "+",
    "+": "+",
    "minus": "-",
    "-": "-",
    "times": "*",
    "multiplied by": "*",
    "*": "*",
    "divided by": "/",
    "/": "/",
    "percent of": "%",
    "% of": "%",
}
_AVAILABILITY = (
    "will i have",
    "do i have",
    "have i got",
    "will we have",
    "do we have",
    "is there",
    "are there",
)
_ITEMS = ("items", "things", "tickets", "books", "bottles", "apples", "pens", "passes")
_SHARING = tuple(
    f"{prefix} {owner} {verb}"
    for prefix in ("if", "can")
    for owner in ("i", "we")
    for verb in ("split", "share", "divide")
)
_GAP = ("a gap of", "a wait of", "a break of")
_MISSING_CLOCK = ReasoningPlan("clarify", "Could you give both times with AM or PM and the day?", "clock")


@dataclass(frozen=True)
class Expression:
    left: Quantity
    op: str = ""
    right: Quantity | None = None

    def evaluate(self) -> Quantity:
        a, b = self.left, self.right
        if b is None:
            return a
        if self.op in ("+", "-", "difference"):
            unit = min(a.unit, b.unit, key=lambda unit: unit.scale)
            x, y = a.in_unit(unit), b.in_unit(unit)
            if self.op == "difference":
                return Quantity(abs(x - y), unit)
            return Quantity(x + y if self.op == "+" else x - y, unit)
        if self.op == "*" and b.unit == NUMBER:
            return Quantity(a.value * b.value, a.unit)
        if self.op in ("*", "%", "each") and a.unit == NUMBER:
            return Quantity(a.value * b.value / (100 if self.op == "%" else 1), b.unit)
        if self.op == "/" and b.unit == NUMBER and b.value:
            return Quantity(a.value / b.value, a.unit)
        raise Unsupported


@dataclass(frozen=True)
class Question:
    expression: Expression | Interval | Offset | Deadline | Balance | Repeated | Share
    relation: str = ""
    threshold: Expression | None = None
    requested: Unit | None = None
    events: tuple[str, str] | None = None

    def solve(self, binary_only: bool) -> ReasoningPlan:
        if isinstance(self.expression, Deadline):
            outcome = self.expression.result()
            if outcome is None:
                return _MISSING_CLOCK
            meets, evidence = outcome
            verdict = "Yes" if meets else "No"
            return ReasoningPlan(
                "answer", f"{verdict}." if binary_only else f"{verdict}, {evidence}.", "clock"
            )
        if isinstance(self.expression, Offset):
            time = self.expression.time()
            return ReasoningPlan("answer", f"That's {time}.", "clock")
        threshold = self.threshold.evaluate() if self.threshold else None
        if isinstance(self.expression, Interval):
            unit = threshold.unit if threshold is not None else self.requested
            if unit is not None and unit.domain != "duration":
                raise Unsupported
            if self.relation in _DIMENSIONS and "duration" not in _DIMENSIONS[self.relation][1]:
                raise Unsupported
            result = self.expression.gap()
            if result is None:
                return _MISSING_CLOCK
            domain = "clock"
        else:
            result = self.expression.evaluate()
            domain = result.unit.domain
        lead = "the gap is" if self.events else "that's"
        if isinstance(self.expression, Expression) and self.expression.op == "each":
            lead = "the subtotal is"
        if isinstance(self.expression, Repeated) and self.expression.container in ("tables", "rows"):
            lead = "that's room for"
        if threshold is not None:
            if self.relation in _DIMENSIONS:
                compare, allowed = _DIMENSIONS[self.relation]
                if result.unit.domain not in allowed:
                    raise Unsupported
            else:
                compare = _RELATIONS[self.relation]
            actual = result.in_unit(threshold.unit)
            verdict = "Yes" if compare(actual, threshold.value) else "No"
            if binary_only:
                reply = f"{verdict}."
            else:
                value = result.spoken() if actual % 1 else Quantity(actual, threshold.unit).spoken()
                reply = f"{verdict}, {lead} {value}."
        else:
            unit = self.requested or result.unit
            value = Quantity(result.in_unit(unit), unit).spoken()
            reply = f"{lead.capitalize()} {value}."
        return ReasoningPlan("answer", reply, domain)


def _expression(words: Words) -> Expression:
    if multiplier := words.take("twice", "double", "triple"):
        return Expression(Quantity(Fraction(3 if multiplier == "triple" else 2)), "*", words.quantity())
    if pair := words.take("the difference between", "the sum of", "the product of"):
        left = words.quantity()
        words.need("and")
        op = {"the difference between": "difference", "the sum of": "+", "the product of": "*"}[pair]
        return Expression(left, op, words.quantity())
    if fraction := words.take("half of", "a quarter of", "a third of"):
        denominator = {"half of": 2, "a quarter of": 4, "a third of": 3}[fraction]
        return Expression(words.quantity(), "/", Quantity(Fraction(denominator)))
    left = words.quantity()
    if words.take("squared"):
        if left.unit != NUMBER:
            raise Unsupported
        return Expression(left, "*", left)
    if words.take("split"):
        n = words.number()
        words.need("ways")
        if n < 2 or n % 1:
            raise Unsupported
        return Expression(left, "/", Quantity(n))
    if words.take(*_ITEMS):
        return _subtotal(words, left)
    if op := words.take(*_OPERATORS):
        return Expression(left, _OPERATORS[op], words.quantity())
    return Expression(left)


def _subtotal(words: Words, count: Quantity) -> Expression:
    if count.unit != NUMBER or count.value < 1 or count.value % 1:
        raise Unsupported
    words.need("at", "for")
    price = words.quantity()
    if price.unit.domain != "money":
        raise Unsupported
    words.need("each", "apiece")
    return Expression(count, "each", price)


def _inventory(words: Words, opening: str) -> Question:
    owner = "we" if "we" in opening else "i"
    initial = amount(words)
    if initial.unit == NUMBER:
        if words.first in PACKAGES and opening != "there are":
            total = packages(words, initial.value)
            return Question(total, *_comparison(words))
        raise Unsupported
    words.take("left", "available")
    words.take(",", ".")
    continuation = words.take("and")
    if opening == "there are":
        owner = words.need("i", "we")
        words.need("need")
    elif not words.take(f"if {owner}", owner) and not continuation:
        raise Unsupported
    if opening == "there are" or words.take("need"):
        return Question(Expression(initial), "at least", Expression(requirement(words, initial, owner)))
    result = balance(words, initial)
    words.take(",", ".")
    if initial.unit.domain == "count" and words.take("how many"):
        words.need(initial.unit.plural)
        words.need(f"do {owner} have left", f"will {owner} have left", "are left")
        return Question(result)
    if words.take("how much is left", f"how much do {owner} have left", f"how much will {owner} have left"):
        return Question(result)
    words.need(f"do {owner} have", f"will {owner} have")
    relation = words.need(*_RELATIONS, *_DIMENSIONS)
    target = Expression(amount(words)) if initial.unit.domain == "count" else _expression(words)
    words.need("left")
    return Question(result, relation, target)


def _comparison(words: Words, *, availability: bool = False) -> tuple[str, Expression]:
    words.take(",")
    relation = words.take(*_RELATIONS, *_DIMENSIONS)
    if not relation and not availability:
        raise Unsupported
    return relation or "at least", _expression(words)


def _question(words: Words) -> Question:
    words.take("hey", "okay", "um", "uh", "quick question", "quick question:")
    words.take(",")
    indirect = words.take("can you tell me", "could you tell me")
    words.take("please")
    if indirect and words.take("if", "whether"):
        expression = _expression(words)
        words.need("is", "are")
        return Question(expression, *_comparison(words))
    if opening := words.take(*_SHARING):
        division = share(words, opening.startswith("if "))
        relation = words.need(*_RELATIONS)
        return Question(division, relation, Expression(required_amount(words, division.total)))
    if opening := words.take(
        "if i have", "i have", "i've got", "if we have", "we have", "we've got", "there are"
    ):
        if "from" in words.tokens[words.index :] or "between" in words.tokens[words.index :]:
            interval = activity_window(words)
            words.take(".", ",")
            return _ask_interval(words, interval)
        return _inventory(words, opening)
    if words.take("can i fit", "can we fit", "could i fit", "could we fit"):
        interval, duration = fit_in_window(words)
        return Question(interval, "at least", Expression(duration))
    if words.following not in ("i", "we") and words.take("do", "will"):
        if "enough" in words.tokens[words.index :]:
            total, required = supplies(words, give=True)
            return Question(total, "at least", Expression(required))
        count = words.quantity()
        words.need(*_ITEMS)
        subtotal = _subtotal(words, count)
        words.need("cost")
        relation, target = _comparison(words)
        return Question(subtotal, relation, target)
    if words.take("can you", "could you"):
        words.take("please")
        if words.take("add"):
            left = words.quantity()
            words.need("and")
            return Question(Expression(left, "+", words.quantity()))
        words.need("calculate")
        expression = _expression(words)
        if not expression.op:
            raise Unsupported
        return Question(expression)
    if words.take("can", "could"):
        total, required = capacity(words)
        return Question(total, "at least", Expression(required))
    if words.take("what time is it", "what time is", "what time will it be"):
        return Question(offset(words))
    if words.take("what's", "what is", "how much is", "calculate") or (indirect and words.take("what")):
        expression = _expression(words)
        if indirect:
            words.take("is")
        if words.take("in"):
            return Question(expression, requested=words.unit())
        if not expression.op:
            raise Unsupported
        return Question(expression)
    if words.take("convert"):
        value = words.quantity()
        words.need("to", "into")
        return Question(Expression(value), requested=words.unit())
    if words.take("how many"):
        unit = words.unit()
        verb = words.take("are there", "are", "is")
        if words.take("in") or (verb and words.first not in ("from", "between")):
            return Question(Expression(words.quantity()), requested=unit)
        return Question(time_range(words), requested=unit)
    if words.take("how long", "how much time"):
        words.take("is there", "is it", "is")
        return Question(time_range(words))
    if words.first in ("from", "between"):
        interval = time_range(words)
        words.take(",")
        words.need("is that", "is it", "is the gap")
        relation, target = _comparison(words)
        return Question(interval, relation, target)
    if words.take(*_AVAILABILITY):
        if words.take(*_GAP):
            relation, target = _comparison(words)
            return Question(time_range(words), relation, target)
        if "gap" in words.tokens[words.index :] and words.take("a"):
            target = Expression(words.quantity())
            words.need("gap")
            return Question(time_range(words), "exactly", target)
        relation, target = _comparison(words, availability=True)
        return Question(time_range(words), relation, target)
    if words.take("does"):
        if "fit" in words.tokens[words.index :]:
            interval, duration = fit_in_window(words, verb_after=True)
            return Question(interval, "at least", Expression(duration))
        left = _expression(words)
        words.need("equal")
        return Question(left, "equal", _expression(words))
    if words.take("is", "are"):
        if "enough" in words.tokens[words.index :] and "cover" not in words.tokens[words.index :]:
            total, required = supplies(words)
            return Question(total, "at least", Expression(required))
        if words.take("the gap"):
            return Question(time_range(words), *_comparison(words))
        if words.following in ("rounds", "sessions", "sets", "shifts", "classes", "breaks", "lessons"):
            n = words.number()
            unit = words.word()
            words.need("of")
            duration = words.quantity()
            if n % 1 or n <= 0 or duration.unit.domain != "duration" or duration.value <= 0:
                raise Unsupported
            words.need("each", "apiece")
            question = Question(Repeated(unit, n, duration), *_comparison(words))
            words.take("altogether", "in total", "total")
            return question
        left = time_range(words) if words.first in ("between", "from") else _expression(words)
        relation, target = _comparison(words)
        return Question(left, relation, target)
    timeline = schedule(words)
    if isinstance(timeline, Deadline):
        return Question(timeline)
    return _ask_interval(words, *timeline)


def _ask_interval(words: Words, interval: Interval, first: str = "", second: str = "") -> Question:
    if words.take("how much time", "how long", "how many minutes"):
        words.take(*_AVAILABILITY)
        relation, target = "", None
    else:
        verb = words.need(*_AVAILABILITY, "is that", "is it", "is the gap")
        described = words.take(*_GAP)
        relation, target = _comparison(words, availability=not described and verb in _AVAILABILITY)
    if first:
        gap_scope(words, first, second)
    else:
        words.take("left", "free", "to spare")
    return Question(interval, relation, target, events=(first, second) if first else None)


def _parse(text: str) -> tuple[Question, bool]:
    words = Words(text)
    question = _question(words)
    words.take(",")
    words.take("please")
    words.take(".", "?")
    binary_only = False
    if question.threshold is not None or isinstance(question.expression, Deadline):
        binary_only = bool(words.take("just yes or no", "answer only yes or no", "yes or no only"))
        if not binary_only:
            words.take("start your answer with yes or no", "start with yes or no", "yes or no")
        words.take(".", "?")
    if words.first:
        raise Unsupported
    return question, binary_only


def _interpret(text: str):
    try:
        question, binary_only = _parse(text)
    except Unsupported:
        trace = analyze(text)
        if trace.conclusion is None:
            raise Unsupported(trace.reason) from None
        result = trace.conclusion
        answer = ReasoningPlan("answer", result.phrase(trace.binary_only), result.domain)
        return (trace.program, trace.bindings), trace.binary_only, answer
    return question, binary_only, question.solve(binary_only)


def plan_reasoning(
    text: str,
    *,
    history: Sequence[str] = (),
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
) -> ReasoningPlan | None:
    if not final or history or len(alternatives) > 8:
        return None
    try:
        question, binary_only, plan = _interpret(text)
        for alternative in alternatives:
            other, format_only, _ = _interpret(alternative)
            if format_only != binary_only:
                return None
            uncertain |= question != other
    except Unsupported:
        return None
    if binary_only and (uncertain or plan.action == "clarify"):
        return None
    if uncertain:
        repeat = "the times" if plan.domain == "clock" else "the calculation"
        return ReasoningPlan("clarify", f"Could you repeat {repeat}?", plan.domain)
    return plan
