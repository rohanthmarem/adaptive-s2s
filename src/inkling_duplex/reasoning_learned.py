from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from .reasoning import ReasoningPlan
from .reasoning import plan_reasoning as combined
from .reasoning_binding import compile_roles, unsupported_scope, verify
from .reasoning_language import Sentence, scan
from .reasoning_program import Conclusion, Program, require
from .reasoning_quantity import NUMBER, Quantity, Unit, Unsupported
from .reasoning_roles import Assignment, Model, assign, family

_MODEL = Path(__file__).resolve().parents[2] / "experiments" / "reasoning" / "role_model.json"
_HOURS = (
    (r"\bthree quarters of an hour\b", "45 minutes"),
    (r"\b(?:a |one )?quarter (?:of an )?hour\b", "15 minutes"),
    (r"\b(?:a |one )?half hour\b", "30 minutes"),
    (r"\b(?:a |one )full hour\b", "one hour"),
)


@lru_cache(maxsize=1)
def default_model() -> Model | None:
    try:
        return Model.load(_MODEL)
    except (KeyError, OSError, ValueError, TypeError):
        return None


@dataclass(frozen=True)
class Decision:
    reason: str
    assignment: Assignment | None = None
    program: Program | None = None
    result: Conclusion | None = None
    binary: bool = False

    def plan(self) -> ReasoningPlan | None:
        if not self.result:
            return None
        return ReasoningPlan("answer", self.result.phrase(self.binary), self.result.domain)


def named_items(s: Sentence) -> Sentence:
    tokens = list(s.tokens)
    if "how" not in tokens or "many" not in tokens:
        return s
    pos = tokens.index("many")
    if pos == 0 or tokens[pos - 1] != "how" or pos + 1 >= len(tokens):
        return s
    noun = tokens[pos + 1]
    if (
        not isinstance(noun, str)
        or not re.fullmatch(r"[a-z]{3,24}s", noun)
        or noun.endswith(("us", "ss", "es", "ies"))
    ):
        return s
    if tokens.count(noun) < 3:
        return s
    facts = list(s.facts)
    labels = []
    for i, t in enumerate(tokens):
        if t != noun or i == pos + 1:
            continue
        require(i > 0 and isinstance(tokens[i - 1], int), "named_item")
        index = tokens[i - 1]
        value = facts[index]
        require(
            isinstance(value, Quantity) and value.unit == NUMBER and not value.value % 1 and value.value >= 0,
            "named_item_unit",
        )
        facts[index] = Quantity(value.value, Unit("count", Fraction(1), noun[:-1], noun))
        labels.append(i)
    return replace(s, tokens=tuple(t for i, t in enumerate(tokens) if i not in labels), facts=tuple(facts))


def decide(s: Sentence, model: Model, *, guard: bool = True, calibrated: bool = True) -> Decision:
    assignment = None
    try:
        assignment = assign(s, model)
        require(not assignment.rejected, "rejected_role")
        if calibrated:
            require(assignment.confidence > model.threshold.get(family(s), 1), "confidence")
        program = compile_roles(s, assignment.roles)
        s.check(program)
        if guard:
            verify(s, program, assignment.roles, model)
        result = program.run()
        require(not s.dimensions or result.evidence.unit.domain in s.dimensions, "dimension")
        result.phrase(s.binary_only)
        return Decision("accepted", assignment, program, result, s.binary_only)
    except Unsupported as e:
        return Decision(str(e) or "unit_mismatch", assignment)


def analyze(text: str, *, guard: bool = True, calibrated: bool = True) -> Decision:
    try:
        require(isinstance(text, str) and 1 <= len(text) <= 512 and "@" not in text, "input")
        for phrase, surface in _HOURS:
            text = re.sub(phrase, surface, text, flags=re.IGNORECASE)
        sentence = named_items(scan(text))
        require(2 <= len(sentence.facts) <= 4, "role_arity")
    except Unsupported as e:
        return Decision(str(e) or "invalid_quantity")
    model = default_model()
    return (
        decide(sentence, model, guard=guard, calibrated=calibrated)
        if model
        else Decision("model_unavailable")
    )


def plan_reasoning(
    text: str,
    *,
    history: Sequence[str] = (),
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
) -> ReasoningPlan | None:
    if history or not final or len(alternatives) > 8:
        return None
    if plan := combined(text):
        if plan.domain in ("clock", "count") and re.search(
            r"\b(?:arrive|reach|make|back|fits? in(?:to)?)\b", text, re.IGNORECASE
        ):
            try:
                if unsupported_scope(scan(text)):
                    return None
            except Unsupported:
                return None
        if not alternatives and not uncertain:
            return plan
        return combined(text, uncertain=uncertain, alternatives=alternatives)
    decision = analyze(text)
    if not decision.result:
        return None
    for alternate in alternatives:
        if alternate == text:
            continue
        other = analyze(alternate)
        if not other.result or other.binary != decision.binary:
            return None
        uncertain |= decision.program != other.program or alternate.lower().strip() != text.lower().strip()
    if uncertain:
        if decision.binary:
            return None
        domain = decision.result.domain
        repeat = "the times" if domain == "clock" else "the calculation"
        return ReasoningPlan("clarify", f"Could you repeat {repeat}?", domain)
    return decision.plan()
