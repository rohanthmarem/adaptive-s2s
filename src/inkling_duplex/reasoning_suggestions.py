from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from .reasoning_preferences import (
    _ANY,
    _BEGIN,
    _BLOCK,
    _LINKS,
    PreferenceForm,
    PreferencePlan,
    Preferences,
    _clean,
    _prefix,
    plan_preferences,
)
from .reasoning_program import require
from .reasoning_quantity import Unsupported


@dataclass(frozen=True)
class Suggestion:
    field: int
    value: str
    mentions: int
    hypotheses: int


@dataclass(frozen=True)
class PreferenceCheck:
    direct_reply: str
    suggestion: Suggestion
    form: PreferenceForm
    prior: Preferences | None

    def reply(
        self,
        text: str,
        *,
        form: PreferenceForm,
        state: Preferences | None = None,
        final: bool = True,
        uncertain: bool = False,
        alternatives: Sequence[str] = (),
    ) -> PreferencePlan | None:
        if (
            not final
            or uncertain
            or len(alternatives) > 8
            or form is not self.form
            or state is not self.prior
        ):
            return None
        try:
            answers = {" ".join(_clean(t)) for t in (text, *alternatives)}
        except Unsupported:
            return None
        i, v = self.suggestion.field, self.suggestion.value
        values = list(state.values) if state else [None] * len(form.facets)
        name = form.facets[i].name
        if answers <= {"no", "no thanks", "incorrect", "thats not right"}:
            return PreferencePlan(
                "clarify", f"What {name} would you prefer?", Preferences(form, tuple(values), i)
            )
        if not answers <= {"yes", "yes please", "correct", "thats right", "yes thats right"}:
            return None
        values[i] = v
        noted = f"{v} for {name}" if v else f"no preference for {name}"
        return PreferencePlan("acknowledge", f"Got it, {noted}.", Preferences(form, tuple(values)), ((i, v),))


_UNSAFE = _BLOCK | {
    "not",
    "no",
    "or",
    "rather",
    "refund",
    "repeat",
    "say",
    "read",
    "write",
    "spell",
    "translate",
    "book",
    "order",
    "previous",
    "previously",
    "was",
    "had",
    "used",
    "cannot",
    "cant",
    "wouldnt",
    "didnt",
    "hasnt",
    "isnt",
    "arent",
    "except",
    "neither",
    "nor",
}


def _spans(text, form, focus):
    tokens = _clean(text)
    require(
        tokens[:1] not in (("what",), ("where",), ("which",), ("when",), ("why",), ("who",))
        or tokens[:2] == ("what", "about"),
        "different_intent",
    )
    mentioned = defaultdict(set)
    while tokens:
        any_phrase, rest = _prefix(tokens, _ANY)
        if any_phrase:
            while rest and rest[0] in _LINKS:
                rest = rest[1:]
            n, hits = form._match(rest)
            if len(hits) == 1:
                kind, field, _ = next(iter(hits))
                if kind == "field":
                    mentioned[field].add("")
                    tokens = rest[n:]
                    continue
            if focus is not None and not rest and not mentioned:
                mentioned[focus].add("")
            tokens = rest
            continue
        require(tokens[0] not in _UNSAFE, "ambiguous_polarity")
        n, hits = form._match(tokens)
        require(len(hits) <= 1, "ambiguous_field")
        if hits:
            kind, field, v = next(iter(hits))
            if kind == "value":
                mentioned[field].add(v)
        tokens = tokens[n or 1 :]
    require(all(len(v) == 1 for v in mentioned.values()), "conflicting_values")
    return {i: next(iter(v)) for i, v in mentioned.items()}


def preference_suggestions(
    text: str,
    *,
    form: PreferenceForm,
    state: Preferences | None = None,
    focus: int | None = None,
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
) -> tuple[Suggestion, ...]:
    if not final or uncertain or len(alternatives) > 8 or state and state.form is not form:
        return ()
    if focus is not None and not 0 <= focus < len(form.facets):
        return ()
    if state and len(state.values) != len(form.facets):
        return ()
    if plan_preferences(
        text, form=form, state=state, focus=focus, use_pending=False, alternatives=alternatives
    ):
        return ()
    try:
        first, *others = (_spans(v, form, focus) for v in (text, *alternatives))
    except Unsupported:
        return ()
    suggestions = []
    for i, value in first.items():
        if state and value == state.values[i]:
            continue
        if any(i in h and h[i] != value for h in others):
            continue
        count = 1 + sum(h.get(i) == value for h in others)
        if others and count < 2:
            continue
        suggestions.append(Suggestion(i, value, count, 1 + len(others)))
    return tuple(suggestions)


def check_preference(
    text: str,
    *,
    form: PreferenceForm,
    focus: int | None,
    state: Preferences | None = None,
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
    verify_explicit: bool = False,
) -> PreferenceCheck | None:
    if focus is None or not 0 <= focus < len(form.facets):
        return None
    if verify_explicit:
        plan = plan_preferences(
            text,
            form=form,
            state=state,
            focus=focus,
            use_pending=False,
            final=final,
            uncertain=uncertain,
            alternatives=alternatives,
        )
        if plan:
            if plan.action != "acknowledge" or len(plan.evidence) != 1 or plan.evidence[0][0] != focus:
                return None
            i, v = plan.evidence[0]
            if state and v == state.values[i]:
                return None
            n = 1 + len(alternatives)
            return _question(Suggestion(i, v, n, n), form, state)
    suggestions = preference_suggestions(
        text, form=form, state=state, focus=focus, final=final, uncertain=uncertain, alternatives=alternatives
    )
    if len(suggestions) != 1 or suggestions[0].field != focus:
        return None
    candidate = suggestions[0]
    if candidate.mentions != candidate.hypotheses:
        return None
    for hypothesis in (text, *alternatives):
        tokens = _clean(hypothesis)
        if len(tokens) > 8:
            return None
        _, tokens = _prefix(tokens, _BEGIN)
        _, tokens = _prefix(tokens, ("i think", "maybe", "probably", "perhaps", "well", "okay", "i guess"))
        _, tokens = _prefix(tokens, _ANY)
        while tokens:
            n, hits = form._match(tokens)
            if hits:
                if any(i != focus or kind == "link" for kind, i, v in hits):
                    return None
                tokens = tokens[n:]
            elif tokens[0] in ("uh", "um", "er", "ah", "please", "the", "for", "then", "i", "guess"):
                tokens = tokens[1:]
            else:
                return None
    return _question(candidate, form, state)


def _question(candidate, form, state):
    name = form.facets[candidate.field].name
    meaning = f"{candidate.value} for {name}" if candidate.value else f"no preference for {name}"
    return PreferenceCheck(f"Did you mean {meaning}?", candidate, form, state)
