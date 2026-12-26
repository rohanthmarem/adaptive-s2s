from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .reasoning_clock import Interval, gap_scope, schedule, time_range
from .reasoning_quantity import NUMBER, Quantity, Unit, Unsupported, Words


@dataclass(frozen=True)
class ReasoningPlan:
    action: Literal["answer", "clarify"]
    direct_reply: str
    domain: str


_RELATIONS = {
    "at least": operator.ge,
    "no less than": operator.ge,
    "at most": operator.le,
    "no more than": operator.le,
    "more than": operator.gt,
    "greater than": operator.gt,
    "over": operator.gt,
    "less than": operator.lt,
    "under": operator.lt,
    "fewer than": operator.lt,
    "exactly": operator.eq,
    "equal to": operator.eq,
    "the same as": operator.eq,
}
_DIMENSIONS = {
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


@dataclass(frozen=True)
class Expression:
    left: Quantity
    op: str = ""
    right: Quantity | None = None

    def evaluate(self) -> Quantity:
        a, b = self.left, self.right
        if b is None:
            return a
        if self.op == "+":
            return Quantity(a.value + b.in_unit(a.unit), a.unit)
        if self.op == "-":
            return Quantity(a.value - b.in_unit(a.unit), a.unit)
        if self.op == "*" and b.unit == NUMBER:
            return Quantity(a.value * b.value, a.unit)
        if self.op in ("*", "%") and a.unit == NUMBER:
            return Quantity(a.value * b.value / (100 if self.op == "%" else 1), b.unit)
        if self.op == "/" and b.unit == NUMBER and b.value:
            return Quantity(a.value / b.value, a.unit)
        raise Unsupported


@dataclass(frozen=True)
class Question:
    expression: Expression | Interval
    relation: str = ""
    threshold: Quantity | None = None
    requested: Unit | None = None
    events: tuple[str, str] | None = None

    def solve(self, binary_only: bool) -> ReasoningPlan:
        if isinstance(self.expression, Interval):
            result = self.expression.gap()
            if result is None:
                return ReasoningPlan(
                    "clarify",
                    "Could you give both times with AM or PM and the day?",
                    "clock",
                )
            domain = "clock"
        else:
            result = self.expression.evaluate()
            domain = result.unit.domain
        lead = "the gap is" if self.events else "that's"
        if self.threshold is not None:
            if self.relation in _DIMENSIONS:
                compare, allowed = _DIMENSIONS[self.relation]
                if result.unit.domain not in allowed:
                    raise Unsupported
            else:
                compare = _RELATIONS[self.relation]
            actual = result.in_unit(self.threshold.unit)
            verdict = "Yes" if compare(actual, self.threshold.value) else "No"
            if binary_only:
                reply = f"{verdict}."
            else:
                value = (
                    result.spoken()
                    if actual % 1
                    else Quantity(actual, self.threshold.unit).spoken()
                )
                reply = f"{verdict}, {lead} {value}."
        else:
            unit = self.requested or result.unit
            value = Quantity(result.in_unit(unit), unit).spoken()
            reply = f"{lead.capitalize()} {value}."
        return ReasoningPlan("answer", reply, domain)


def _expression(words: Words) -> Expression:
    left = words.quantity()
    if op := words.take(*_OPERATORS):
        return Expression(left, _OPERATORS[op], words.quantity())
    return Expression(left)


def _comparison(words: Words, *, availability: bool = False) -> tuple[str, Quantity]:
    relation = words.take(*_RELATIONS, *_DIMENSIONS)
    if not relation and not availability:
        raise Unsupported
    return relation or "at least", words.quantity()


def _question(words: Words) -> Question:
    words.take("hey", "okay", "um", "uh", "quick question")
    words.take(",")
    indirect = words.take("can you tell me", "could you tell me")
    words.take("please")
    if words.take("what's", "what is", "how much is", "calculate") or (
        indirect and words.take("what")
    ):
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
        words.take("are there", "are", "is that", "is")
        if words.take("in"):
            return Question(Expression(words.quantity()), requested=unit)
        return Question(time_range(words), requested=unit)
    if words.take("how long", "how much time"):
        words.take("is there", "is it", "is")
        return Question(time_range(words))
    if words.take(
        "is there",
        "are there",
        "do i have",
        "will i have",
        "do we have",
        "will we have",
    ):
        relation, target = _comparison(words, availability=True)
        return Question(time_range(words), relation, target)
    if words.take("is", "are"):
        left = (
            time_range(words)
            if words.first in ("between", "from")
            else _expression(words)
        )
        relation, target = _comparison(words)
        return Question(left, relation, target)
    interval, first, second = schedule(words)
    if words.take("how much time", "how long", "how many minutes"):
        words.take(
            "do i have",
            "do we have",
            "will i have",
            "will we have",
            "is there",
            "are there",
        )
        relation, target = "", None
    else:
        words.need(
            "will i have",
            "do i have",
            "will we have",
            "do we have",
            "is there",
            "are there",
        )
        relation, target = _comparison(words, availability=True)
    gap_scope(words, first, second)
    return Question(interval, relation, target, events=(first, second))


def _parse(text: str) -> tuple[Question, bool]:
    words = Words(text)
    question = _question(words)
    words.take(",")
    words.take("please")
    words.take(".", "?")
    binary_only = False
    if question.threshold is not None:
        binary_only = bool(
            words.take("just yes or no", "answer only yes or no", "yes or no only")
        )
        if not binary_only:
            words.take(
                "start your answer with yes or no", "start with yes or no", "yes or no"
            )
        words.take(".", "?")
    if words.first:
        raise Unsupported
    return question, binary_only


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
        question, binary_only = _parse(text)
        plan = question.solve(binary_only)
        for alternative in alternatives:
            other, format_only = _parse(alternative)
            other.solve(format_only)
            uncertain |= (question, binary_only) != (other, format_only)
    except Unsupported:
        return None
    if uncertain:
        return ReasoningPlan(
            "clarify", "Could you repeat the calculation?", plan.domain
        )
    return plan
