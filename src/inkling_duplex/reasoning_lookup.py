from __future__ import annotations

import re
from collections.abc import Sequence

from .reasoning_program import require
from .reasoning_quantity import Unsupported
from .reasoning_records import (
    Column,
    Query,
    RecordBook,
    RecordPlan,
    Reference,
    _checked,
    _prefix,
    words,
)

_REQUEST = (
    "i would like to know",
    "i'd like to know",
    "i'd like",
    "i need",
    "i want",
    "can i have",
    "can i get",
    "could i have",
    "could i get",
    "may i have",
    "may i get",
    "can you",
    "could you",
    "would you",
)
_VERB = ("give me", "tell me", "read me", "show me", "remind me of", "give", "say", "read")
_WH = ("what is", "what are", "what's", "what’s", "whats", "what", "which")
_FOLLOW = ("what about", "how about", "and", "also")
_REPLACE = ("no i meant", "sorry i meant", "i meant", "no make that", "make that", "actually")
_REJECT = {
    "except",
    "instead",
    "unless",
    "not",
    "never",
    "rather",
    "wait",
    "cancel",
    "don't",
    "only",
    "before",
    "after",
    "stop",
    "hold",
    "ignore",
    "or",
    "no",
    "but",
}
_ARTICLE = ("the",)
_REF = (
    ("for", "it"),
    ("for", "that"),
    ("of", "it"),
    ("of", "that"),
    ("is", "it"),
    ("is", "it", "in"),
    ("is", "it", "located", "in"),
)
_PLAIN = re.compile(r"[\w ,.'’/&:()-]{1,240}")


class YesNoColumn(Column):
    pass


def _identity(book, key, phrase):
    return tuple(i for i, j in book._items.get(phrase, ()) if j == key)


def lookup_reference(book: RecordBook, key: int, value: str) -> Reference | None:
    if not 0 <= key < len(book.columns) or not isinstance(value, str):
        return None
    phrase = words(value)
    found = _identity(book, key, phrase)
    if len(found) != 1:
        return None
    return Reference(book, (), ((key, phrase),), found)


def _field(book, rest):
    for size in range(min(len(rest), book._max_length), 0, -1):
        labels = book._tags.get(rest[:size])
        if labels:
            require(len(labels) == 1, "overlapping_fields")
            return labels[0], rest[size:]
    raise Unsupported("unbound_field")


def _unpack(book, key, state, text):
    require(isinstance(text, str) and len(text) <= 240, "input")
    raw = text.strip().rstrip("?!.").strip()
    require(_PLAIN.fullmatch(raw) and not re.search(r"\.\s", raw), "unsupported_form")
    tokens = tuple(t for t in words(raw) if t != ",")
    require(0 < len(tokens) <= 48, "length")
    _, tokens = _prefix(tokens, ("please",))
    if tokens[-1:] == ("please",):
        tokens = tokens[:-1]
    replace, tokens = _prefix(tokens, _REPLACE)
    follow, tokens = _prefix(tokens, _FOLLOW)
    if replace or follow:
        require(state is not None, "missing_context")
    if (
        state
        and state.fields
        and (replace or follow or state.pending == key)
        and _identity(book, key, tokens)
    ):
        require(not set(tokens) & _REJECT and tokens not in book._tags, "ambiguous_change")
        return Query(state.fields, ((key, tokens),), False, False)
    require(not replace, "unsupported_correction")
    yesno, rest = _prefix(tokens, ("does it have", "does that have", "does it offer", "does that offer"))
    if yesno:
        require(state and state.rows and not set(rest) & _REJECT, "unbound_boolean")
        _, rest = _prefix(rest, ("a", "the", "an"))
        column, tail = _field(book, rest)
        require(not tail and isinstance(book.columns[column], YesNoColumn), "expected_boolean")
        require(book.rows[state.rows[0]][column].casefold() in ("yes", "no", ""), "expected_boolean_value")
        return Query((column,), state.conditions, False, False)
    lead, tokens = _prefix(tokens, _REQUEST)
    _, tokens = _prefix(tokens, ("please",))
    verb, tokens = _prefix(tokens, _VERB)
    require(lead not in ("can you", "could you", "would you") or verb, "missing_verb")
    brief, tokens = _prefix(tokens, ("only", "just"))
    wh, tokens = _prefix(tokens, _WH)
    short = bool(brief or tokens[-1:] == ("only",))
    if tokens[-1:] == ("only",):
        tokens = tokens[:-1]
    require(tokens and not set(tokens) & _REJECT, "unsupported_input")
    subject = ()
    if tokens[:1] == ("its",):
        require(state and state.rows, "missing_reference")
        tokens = tokens[1:]
        subject = state.conditions
    fields = []
    while tokens:
        _, tokens = _prefix(tokens, _ARTICLE)
        column, tokens = _field(book, tokens)
        require(column not in fields and len(fields) < 3, "duplicate_or_long")
        fields.append(column)
        if not tokens:
            break
        if tokens in _REF:
            require(not subject and state and state.rows, "missing_reference")
            subject = state.conditions
            break
        if tokens[0] in ("for", "of"):
            phrase = tokens[1:]
            require(not subject and _identity(book, key, phrase), "unknown_key")
            subject = ((key, phrase),)
            break
        if tokens[0] == "and":
            tokens = tokens[1:]
            require(tokens, "dangling_conjunction")
    if not subject and state:
        subject = state.conditions
    require(not short or len(fields) == 1, "strict_format")
    require(subject or not short and (wh or lead or verb or state), "unbound_request")
    require(subject or key not in fields, "unbound_key")
    return Query(tuple(fields), subject, short, False)


def plan_lookup(
    text: str,
    *,
    book: RecordBook,
    key: int,
    state: Reference | None = None,
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
) -> RecordPlan | None:
    if not final or uncertain or len(alternatives) > 8 or not 0 <= key < len(book.columns):
        return None
    if state is not None:
        if state.source is not book or state.suggestion or state.pending not in (None, key):
            return None
        if state.pending is None:
            if len(state.conditions) != 1 or state.conditions[0][0] != key or len(state.rows) != 1:
                return None
            if _identity(book, key, state.conditions[0][1]) != state.rows:
                return None
        elif state.conditions or state.rows:
            return None
    try:
        query = _unpack(book, key, state, text)
        if any(_unpack(book, key, state, alt) != query for alt in alternatives):
            return None
        if not query.conditions:
            name = _checked(book.columns[key].name.replace("_", " "))
            pending = Reference(book, query.fields, (), (), key)
            return RecordPlan("clarify", f"Which {name} do you mean?", (), pending)
        if len(_identity(book, key, query.conditions[0][1])) != 1:
            require(not query.short, "strict_format")
            return RecordPlan(
                "clarify",
                "More than one entry matches. Which one do you mean?",
                (),
                Reference(book, query.fields, (), (), key),
            )
        return book._resolve(query)
    except Unsupported:
        return None
