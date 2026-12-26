from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

from .reasoning import ReasoningPlan
from .reasoning_numeric import (
    _HYPHEN,
    _INFIX,
    _LITERAL,
    _TRANSLATE,
    _VERBS,
    _convert,
    _operand,
    _spoken,
    _unit,
)
from .reasoning_program import Program, require
from .reasoning_quantity import (
    CENT,
    DOLLAR,
    NUMBER,
    Quantity,
    Unit,
    Unsupported,
    Words,
    normalized_text,
)

Tokens = tuple[str, ...]
_LEX = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+|[-+*/%!?.,°$¢()^]")
_GROUPED = re.compile(r"(?<![\w.,])([1-9][0-9]{0,2}),([0-9]{3})\b(?!,\d)")
_INFIXES = {tuple(t.split()): op for op, aliases in _INFIX.items() for t in aliases}
_INFIXES.update(
    {("raised", "to", "the", "power", "of"): "power", ("to", "the", "power", "of"): "power", ("^",): "power"}
)
_PREFIXES = {
    ("square", "root", "of"): "root",
    ("square", "of"): "square",
    ("cube", "of"): "cube",
    ("half", "of"): "half",
    ("one", "half", "of"): "half",
    ("a", "quarter", "of"): "quarter",
    ("a", "third", "of"): "third",
    ("double",): "twice",
    ("twice",): "twice",
    ("triple",): "triple",
}
_POSTFIX = {"squared": "square", "cubed": "cube"}
_CONNECTORS = {
    "sum": ("add", ("and",)),
    "product": ("multiply", ("and",)),
    "quotient": ("divide", ("and",)),
    "difference": ("difference", ("and",)),
    **{op: (op, links) for op, links in _VERBS.items()},
}
_PHRASES = {
    "root": "the square root of",
    "square": "the square of",
    "cube": "the cube of",
    "half": "half of",
    "quarter": "a quarter of",
    "third": "a third of",
    "twice": "twice",
    "triple": "three times",
}
_CURRENCY = {"dollar": DOLLAR, "dollars": DOLLAR, "cent": CENT, "cents": CENT, "¢": CENT}
_OPERATORS = {part[0] for part in _INFIXES} | set(_POSTFIX) | set(_CONNECTORS)
_POWER = {"square": 2, "cube": 3}


class Cursor(Words):
    def __init__(self, tokens: Tokens):
        self.tokens = list(tokens)
        self.index = 0

    def rest(self):
        return tuple(self.tokens[self.index :])


def _tokens(text: str) -> Tokens:
    source = _HYPHEN.sub(r"\1 ", normalized_text(text, 320).translate(_TRANSLATE)).strip()
    require(not re.search(r"\w-|-\s*-|[0-9]\.[0-9]+\.", source.rstrip(".?!")), "dash_or_decimal")
    source = _GROUPED.sub(r"\1\2", source)
    fields = tuple(_LEX.findall(source))
    require(1 <= len(fields) <= 56 and "".join(fields) == "".join(source.split()), "token")
    require(fields.count("(") == fields.count(")") <= 4, "group_count")
    require(sum(t in _OPERATORS for t in fields) <= 8, "expression_size")
    if fields[-1] in ("?", ".", "!"):
        fields = fields[:-1]
    if fields[-1:] == ("please",):
        fields = fields[:-1]
        if fields[-1:] == (",",):
            fields = fields[:-1]
    return fields


def _measurement(w: Cursor):
    if w.first in _CURRENCY:
        return _CURRENCY[w.word()]
    return _unit(w)


def _atom(tokens: Tokens) -> Quantity | None:
    w = Cursor(tokens)
    prefix = w.take("$")
    try:
        q = _operand(w)
    except Unsupported:
        return None
    if prefix:
        if q.unit != NUMBER:
            return None
        q = Quantity(q.value, DOLLAR)
    elif q.unit == NUMBER and w.first in _CURRENCY:
        q = Quantity(q.value, _measurement(w))
    if w.first or q.unit.domain == "money" and (q.value * q.unit.scale) % 1:
        return None
    return q


def _sqrt(a: Quantity, final: bool) -> Quantity:
    require(a.unit == NUMBER and a.value >= 0, "root_type")
    n, d = a.value.numerator, a.value.denominator
    r, s = isqrt(n), isqrt(d)
    if r * r == n and s * s == d:
        return Quantity(Fraction(r, s))
    require(final, "irrational_intermediate")
    scale = 10**12
    low = Fraction(isqrt(n * scale**2 // d), scale)
    high = low + Fraction(1, scale)
    rounded = round(low, 4)
    require(
        rounded == round(high, 4) and max(abs(low - rounded), abs(high - rounded)) <= low / 1000,
        "root_precision",
    )
    return Quantity((low + high) / 2)


@dataclass(frozen=True)
class Expression:
    op: str
    args: tuple[Quantity | Expression, ...]
    target: Unit | None = None

    def _step(self, values, final):
        a = values[0]
        if self.op == "convert":
            require(self.target is not None, "target")
            return _convert(a, self.target)
        require(all(q.unit.domain not in ("ambiguous_volume", "temperature") for q in values), "unit_type")
        if self.op == "root":
            return _sqrt(a, final)
        if self.op in _POWER or self.op == "power":
            exponent = _POWER[self.op] if self.op in _POWER else values[1].value
            require(
                all(q.unit == NUMBER for q in values) and exponent % 1 == 0 and 1 <= exponent <= 9, "exponent"
            )
            require(a.value >= 0, "negative_base")
            return Quantity(a.value ** int(exponent))
        if self.op == "difference":
            q = Program(values, (0, 1, "subtract")).run().evidence
            return Quantity(abs(q.value), q.unit)
        return Program(values, (*range(len(values)), self.op)).run().evidence

    def _evaluate(self, steps: list[str], final: bool):
        values = tuple(t if isinstance(t, Quantity) else t._evaluate(steps, False) for t in self.args)
        if self.op == "convert" and isinstance(self.args[0], Expression) and values[0].unit == self.target:
            return values[0]
        result = self._step(values, final)
        require(
            result.unit.domain != "money" or not (result.value * result.unit.scale) % 1, "fractional_cent"
        )
        names = [q.spoken() for q in values]
        subject = names[0]
        if self.op == "difference":
            subject = f"the difference between {names[0]} and {names[1]}"
        elif self.op in _PHRASES:
            subject = f"{_PHRASES[self.op]} {names[0]}"
        elif len(names) == 2:
            second = names[1].replace("minus ", "negative ", 1)
            operator = "to the power of" if self.op == "power" else _LITERAL[self.op]
            subject = f"{subject} {operator} {second}"
        phrase = _spoken(result) if final else result.spoken()
        steps.append(f"{subject[0].upper() + subject[1:]} is {phrase}.")
        return result

    def result(self):
        return self._evaluate([], True)

    def response(self):
        steps = []
        result = self._evaluate(steps, True)
        text = " ".join(steps)
        require(len(text) <= 200, "speech_size")
        return ReasoningPlan("answer", text, result.unit.domain)


def _structure(term):
    if isinstance(term, Quantity):
        return term
    parts = []
    for child in term.args:
        part = _structure(child)
        if term.op in ("add", "multiply") and isinstance(child, Expression) and child.op == term.op:
            parts.extend(part[1])
        else:
            parts.append(part)
    return term.op, tuple(parts)


def _cost(term):
    if isinstance(term, Quantity):
        return 0
    return 1 + sum(map(_cost, term.args))


class Chart:
    def __init__(self):
        self.spans: dict[Tokens, tuple[Quantity | Expression, ...]] = {}

    def parse(self, tokens):
        if not tokens:
            return ()
        if tokens not in self.spans:
            require(len(self.spans) < 160, "span_limit")
            found = []
            for candidate in self._read(tokens):
                if found and _structure(candidate) == _structure(found[0]):
                    continue
                found.append(candidate)
                if len(found) > 1:
                    break
            self.spans[tokens] = tuple(found)
        return self.spans[tokens]

    def _split(self, op, left, right, reverse=False):
        if op in ("add", "subtract") and right[:1] in (("-",), ("minus",)):
            return
        for a in self.parse(left):
            for b in self.parse(right):
                yield Expression(op, (b, a) if reverse else (a, b))

    def _read(self, tokens):
        if atom := _atom(tokens):
            yield atom
        level = 0
        top = []
        for i, t in enumerate(tokens):
            if t == "(":
                level += 1
            elif t == ")":
                level -= 1
                if level < 0:
                    return
            if not level:
                top.append(i)
        if level:
            return
        if tokens[0] == "(" and top == [len(tokens) - 1]:
            yield from self.parse(tokens[1:-1])
            return
        first = int(tokens[0] == "the")
        if first == len(tokens):
            return
        head = tokens[first]
        if head in _CONNECTORS and (not first or head not in _VERBS):
            op, links = _CONNECTORS[head]
            start = first + 1
            if head not in _VERBS:
                connector = "between" if head == "difference" else "of"
                if tokens[start : start + 1] != (connector,):
                    return
                start += 1
            for i in top:
                if i > start and tokens[i] in links:
                    yield from self._split(op, tokens[start:i], tokens[i + 1 :], head == "subtract")
        for part, op in _PREFIXES.items():
            end = first + len(part)
            if tokens[first:end] == part:
                for a in self.parse(tokens[end:]):
                    yield Expression(op, (a,))
        if tokens[-1] in _POSTFIX:
            for a in self.parse(tokens[:-1]):
                yield Expression(_POSTFIX[tokens[-1]], (a,))
        for i in reversed(top):
            if i > 0 and tokens[i] in _OPERATORS:
                for part, op in _INFIXES.items():
                    end = i + len(part)
                    if tokens[i:end] == part:
                        yield from self._split(op, tokens[:i], tokens[end:])


def _request(fields: Tokens):
    w = Cursor(fields)
    if w.take("hey", "okay", "um", "uh", "quick question"):
        w.take(",")
    w.take("please")
    modal = w.take("can you", "could you", "would you", "will you")
    if modal:
        w.take("please")
    indirect = w.take("tell me", "give me", "let me know")
    if not modal and not indirect:
        indirect = w.take("i want to know", "i need to know", "i'd like to know", "i would like to know")
    quantifier = w.take("how many", "how much")
    if quantifier and not w.take("is"):
        target = _measurement(w)
        require(target != NUMBER, "unknown_unit")
        w.need("are there in", "are in", "is in", "in", "is", "are", "do i get from")
        return w.rest(), target
    converting = w.take("convert", "express")
    calculation = w.take("calculate", "compute", "evaluate", "find") if not converting else ""
    if not converting and not calculation:
        question = w.take("what is", "what's", "whats", "what are")
        if indirect and not question and w.take("what"):
            require(w.tokens[-1] in ("is", "equals"), "question_end")
            w.tokens.pop()
            question = True
        require(question or indirect or w.first in _VERBS or quantifier, "request")
    w.take("the result of", "the value of", "the answer to", "the solution to")
    body = w.rest()
    require("/" not in body or calculation, "ambiguous_slash")
    for i, t in enumerate(body):
        if t not in ("to", "as", "into", "in"):
            continue
        unit = Cursor(body[i + 1 :])
        dest = _measurement(unit)
        if dest != NUMBER and not unit.first:
            stop = i - 1 if t == "to" and i and body[i - 1] == "converted" else i
            return body[:stop], dest
    require(not converting, "target")
    return body, None


def parse_expression(text: str) -> Expression:
    body, target = _request(_tokens(text))
    candidates = Chart().parse(body)
    require(len(candidates) == 1, "missing_or_ambiguous")
    root = candidates[0]
    if target:
        root = Expression("convert", (root,), target)
    require(isinstance(root, Expression) and _cost(root) <= 4, "operation_count")
    return root


def plan_expression(
    text: str,
    *,
    history: Sequence[str] = (),
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
) -> ReasoningPlan | None:
    if history or not final or len(alternatives) > 8:
        return None
    try:
        expr = parse_expression(text)
        for alternative in alternatives:
            uncertain |= parse_expression(alternative) != expr
        response = expr.response()
        if uncertain:
            return ReasoningPlan("clarify", "Could you repeat the calculation?", response.domain)
        return response
    except Unsupported:
        return None
