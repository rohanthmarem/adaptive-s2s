from __future__ import annotations

import itertools
from dataclasses import dataclass

from .reasoning_audit import audit
from .reasoning_clock import Clock
from .reasoning_language import Sentence, Token, scan
from .reasoning_ledger import ledger
from .reasoning_program import Code, Conclusion, Program, require
from .reasoning_quantity import Unsupported
from .reasoning_story import story
from .reasoning_timeline import timeline

_BINARY = {
    ("plus",): "add",
    ("+",): "add",
    ("minus",): "subtract",
    ("-",): "subtract",
    ("times",): "multiply",
    ("*",): "multiply",
    ("multiplied", "by"): "multiply",
    ("lots", "of"): "multiply",
    ("groups", "of"): "multiply",
    ("divided", "by"): "divide",
    ("/",): "divide",
    ("percent", "of"): "percent",
    ("%", "of"): "percent",
}
_PREFIX = {
    ("half", "of"): "half",
    ("a", "quarter", "of"): "quarter",
    ("a", "third", "of"): "third",
    ("twice",): "twice",
    ("double",): "twice",
    ("triple",): "triple",
}
_COMPUTE = (("what", "is"), ("what's",), ("how", "much", "is"), ("calculate",), ("compute",))


@dataclass(frozen=True)
class Analysis:
    program: Program | None
    conclusion: Conclusion | None
    reason: str
    binary_only: bool = False
    bindings: tuple[Token, ...] = ()


def _expression(tokens: tuple[Token, ...]) -> Code:
    positions = [i for i, t in enumerate(tokens) if isinstance(t, int)]
    require(positions and positions[-1] == len(tokens) - 1, "operand")
    first = positions[0]
    result = (tokens[first],)
    if first:
        key = tokens[:first]
        require(key in _PREFIX, "modifier")
        result += (_PREFIX[key],)
    previous = ""
    for i, j in itertools.pairwise(positions):
        op = _BINARY.get(tokens[i + 1 : j])
        require(op, "operator")
        require(not previous or previous == op and op in {"add", "multiply"}, "precedence")
        result += (tokens[j], op)
        previous = op
    return result


def _arithmetic(s: Sentence) -> Program:
    tokens = s.tokens
    if not s.relation:
        prefix = next((x for x in _COMPUTE if tokens[: len(x)] == x), None)
        require(prefix, "arithmetic_request")
        code = _expression(tokens[len(prefix) :])
        require(len(code) > 1, "no_operator")
        return Program(s.facts, code)
    cut = tokens.index("@")
    left, right = tokens[:cut], tokens[cut + 1 :]
    if left[:1] in (("is",), ("are",), ("do",), ("does",), ("would",), ("will",)):
        left = left[1:]
    elif left[-1:] in (("is",), ("are",)):
        left = left[:-1]
    else:
        raise Unsupported("arithmetic_request")
    return Program(s.facts, _expression(left), s.relation, _expression(right))


def _compile(s: Sentence) -> Program:
    if any(isinstance(q, Clock) for q in s.facts):
        return timeline(s)
    if all(q.unit.domain == "duration" for q in s.facts) and "enough" in s.tokens:
        return timeline(s)
    if "how" in s.tokens and "many" in s.tokens and s.tokens[0] != "how":
        return story(s)
    if any(q.unit.domain == "count" for q in s.facts) or set(s.tokens) & {"have", "had", "has", "budget"}:
        return ledger(s)
    return _arithmetic(s)


def analyze(text: str) -> Analysis:
    try:
        sentence = scan(text)
        program = _compile(sentence)
        sentence.check(program)
        audit(text, sentence, program)
        result = program.run()
        require(
            not sentence.dimensions or result.evidence.unit.domain in sentence.dimensions,
            "comparison_dimension",
        )
        result.phrase(sentence.binary_only)
        bindings = tuple(t for t in sentence.tokens if t not in (",", "."))
        return Analysis(program, result, "accepted", sentence.binary_only, bindings)
    except Unsupported as failure:
        return Analysis(None, None, str(failure) or "invalid_quantity")
