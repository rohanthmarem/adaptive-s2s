from __future__ import annotations

import re
from collections.abc import Sequence

from .reasoning_lookup import plan_lookup
from .reasoning_records import RecordBook, RecordPlan, Reference, words

_FILLER = re.compile(r"\b(?:uh+|um+|er+|ah+)\b", re.IGNORECASE)
_REPEAT = re.compile(r"\b(the|a|an|and|i|can|could|please)(?:[ ,]+\1\b)+", re.IGNORECASE)
_EXPLICIT = re.compile(
    r"^(?:please )?(?:(?:and|also) )?(?:what|whats|what's|which|does|give|read|show|say|tell|remind|"
    r"(?:can|could|would|may) (?:i|you))\b"
)


def _spoken(text, book):
    if not isinstance(text, str) or len(text) > 240:
        return text
    if not (_FILLER.search(text) or _REPEAT.search(text)):
        return text
    terms = words(text)
    if any(term in {"of", "for", "meant", "actually"} for term in terms):
        return text
    for i in range(len(terms)):
        for n in range(1, min(book._max_length, len(terms) - i) + 1):
            part = terms[i : i + n]
            if part in book._tags or part in book._items:
                phrase = " ".join(part)
                if _FILLER.search(phrase) or _REPEAT.search(phrase):
                    return text
    smooth = _REPEAT.sub(r"\1", _FILLER.sub(" ", text))
    return smooth.strip(" ,")


def _explicit(text):
    return _EXPLICIT.match(" ".join(words(text)))


def plan_followup(
    text: str,
    *,
    book: RecordBook,
    key: int,
    state: Reference | None = None,
    selectable: Sequence[int] = (),
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
    allow_disfluencies: bool = True,
) -> RecordPlan | None:
    if not final or uncertain or len(alternatives) > 8 or state is None or state.source is not book:
        return None
    inputs = (text, *alternatives)
    if allow_disfluencies and state.pending is None:
        inputs = tuple(_spoken(t, book) for t in inputs)
    reply = plan_lookup(inputs[0], book=book, key=key, state=state, alternatives=inputs[1:])
    if reply and set(reply.state.fields).intersection(selectable) and any(not _explicit(t) for t in inputs):
        return None
    return reply
