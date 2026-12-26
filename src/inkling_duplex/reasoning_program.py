from __future__ import annotations

import operator
from dataclasses import dataclass
from fractions import Fraction

from .reasoning_clock import Clock, Interval
from .reasoning_quantity import MINUTE, NUMBER, Quantity, Unit, Unsupported

Code = tuple[int | str, ...]
Fact = Quantity | Clock
_ORDER = {
    "lt": operator.lt,
    "le": operator.le,
    "eq": operator.eq,
    "ge": operator.ge,
    "gt": operator.gt,
}
_SCALE = {
    "half": Fraction(1, 2),
    "quarter": Fraction(1, 4),
    "third": Fraction(1, 3),
    "twice": Fraction(2),
    "triple": Fraction(3),
}


def require(condition: object, reason: str) -> None:
    if not condition:
        raise Unsupported(reason)


@dataclass(frozen=True)
class Conclusion:
    evidence: Quantity
    verdict: bool | None
    domain: str

    def phrase(self, binary_only: bool) -> str:
        if self.verdict is None:
            require(not binary_only, "format")
            return f"That's {self.evidence.spoken()}."
        verdict = "Yes" if self.verdict else "No"
        if binary_only:
            return verdict + "."
        lead = "the gap is" if self.domain == "clock" else "that's"
        return f"{verdict}, {lead} {self.evidence.spoken()}."


def _combine(op: str, a: Fact, b: Fact) -> Quantity:
    if op in ("elapsed", "overnight"):
        require(isinstance(a, Clock) and isinstance(b, Clock), "clock_type")
        if op == "overnight":
            require(a.explicit and b.explicit and b.minutes < a.minutes, "day")
            return Quantity(Fraction(b.minutes + 1440 - a.minutes), MINUTE)
        elapsed = Interval(a, b).gap()
        require(elapsed is not None, "ambiguous_clock")
        return elapsed
    require(isinstance(a, Quantity) and isinstance(b, Quantity), "quantity_type")
    if op in ("add", "subtract", "remaining"):
        unit = min(a.unit, b.unit, key=lambda u: u.scale)
        x, y = a.in_unit(unit), b.in_unit(unit)
        delta = x + y if op == "add" else x - y
        require(op != "remaining" or delta >= 0, "overdrawn")
        return Quantity(delta, unit)
    if op == "groups":
        require(a.unit.domain == "count" and a.value > 0 and a.value % 1 == 0, "group_count")
        require(b.value > 0 and b.unit != NUMBER, "per_group")
        return Quantity(a.value * b.value, b.unit)
    if op == "divide":
        require(b.unit == NUMBER and b.value, "denominator")
        return Quantity(a.value / b.value, a.unit)
    if op == "multiply" and b.unit == NUMBER:
        return Quantity(a.value * b.value, a.unit)
    if op in ("multiply", "percent"):
        require(a.unit == NUMBER, "multiplier")
        return Quantity(a.value * b.value / (100 if op == "percent" else 1), b.unit)
    raise Unsupported("unknown_operation")


@dataclass(frozen=True)
class Program:
    facts: tuple[Fact, ...]
    left: Code
    relation: str = ""
    right: Code = ()
    requested: Unit | None = None

    def run(self) -> Conclusion:
        require(1 <= len(self.facts) <= 10 and len(self.left) + len(self.right) <= 24, "bounds")
        used = set()

        def execute(code: Code) -> Quantity:
            stack = []
            for op in code:
                if type(op) is int:
                    require(0 <= op < len(self.facts) and op not in used, "source_reference")
                    stack.append(self.facts[op])
                    used.add(op)
                elif op in _SCALE:
                    require(stack and isinstance(stack[-1], Quantity), "scale_type")
                    q = stack.pop()
                    stack.append(Quantity(q.value * _SCALE[op], q.unit))
                elif op == "seats":
                    require(stack and isinstance(stack[-1], Quantity), "occupancy")
                    q = stack.pop()
                    require(
                        q.unit.domain == "count"
                        and q.unit.singular in {"person", "student", "guest", "child", "kid"},
                        "occupancy",
                    )
                    stack.append(Quantity(q.value, Unit("count", Fraction(1), "seat", "seats")))
                else:
                    require(len(stack) >= 2, "missing_operand")
                    b, a = stack.pop(), stack.pop()
                    stack.append(_combine(op, a, b))
            require(len(stack) == 1 and isinstance(stack[0], Quantity), "incomplete_program")
            return stack[0]

        answer = execute(self.left)
        verdict = None
        if self.right or self.relation:
            require(self.relation in _ORDER and self.requested is None, "relation")
            target = execute(self.right)
            amount = answer.in_unit(target.unit)
            verdict = _ORDER[self.relation](amount, target.value)
            if not amount % 1:
                answer = Quantity(amount, target.unit)
        elif self.requested:
            answer = Quantity(answer.in_unit(self.requested), self.requested)
        require(len(used) == len(self.facts), "unused_fact")
        require(answer.unit.domain != "count" or (answer.value >= 0 and not answer.value % 1), "partial_item")
        domain = "clock" if any(isinstance(x, Clock) for x in self.facts) else answer.unit.domain
        return Conclusion(answer, verdict, domain)
