from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from .reasoning_program import require
from .reasoning_quantity import Unsupported

Words = tuple[str, ...]
Cell = tuple[int, int]
Condition = tuple[int, Words]
_TOKEN = re.compile(r"[^\W_]+(?:['.:/-][^\W_]+)*|[^\w\s]")
_MISSING = {"", "-", "n/a", "unknown", "none", "null", "not available"}
_LINKS = frozenset(
    [
        "my",
        "our",
        "the",
        "a",
        "an",
        "of",
        "is",
        "are",
        "was",
        "were",
        "for",
        "at",
        "on",
        "in",
        "to",
        "with",
        "and",
        "by",
        "from",
    ]
)
_POINTERS = frozenset(
    ["it", "its", "that", "this", "those", "these", "them", "their", "his", "her", "he", "she", "they"]
)
_GENERIC = (
    _LINKS
    | _POINTERS
    | frozenset(
        [
            "please",
            "what",
            "which",
            "who",
            "where",
            "when",
            "just",
            "only",
            "all",
            "about",
            "no",
            "i",
            "meant",
        ]
    )
)
_NEGATIVE = frozenset(
    [
        "not",
        "no",
        "don't",
        "never",
        "unless",
        "except",
        "instead",
        "before",
        "after",
        "cancel",
        "change",
        "stop",
        "hold",
        "wait",
    ]
)
_LEADS = (
    "please",
    "can you please",
    "could you please",
    "would you please",
    "can you",
    "could you",
    "would you",
)
_REQUESTS = ("tell me", "give me", "show me", "remind me of", "check", "list", "name")
_CORRECTIONS = ("no i meant", "sorry i meant", "i meant", "no make that", "make that", "actually", "no")
_WH = frozenset(("what", "which", "who", "where", "when"))
_SAFE = re.compile(r"[^<>{}\[\]|\n\r\t!?;]{1,72}")
_PLAIN = re.compile(r"[\w .,'’/&:()+%-]{1,240}")


def words(value: str) -> Words:
    return tuple(_TOKEN.findall(value.casefold().replace("’", "'").replace("_", " ")))


def _forms(name):
    pieces = words(name)
    if not pieces:
        return
    yield pieces
    end = pieces[-1]
    if end.isalpha() and len(end) > 2:
        if end.endswith("ies"):
            yield (*pieces[:-1], end[:-3] + "y")
        elif end.endswith("s") and not end.endswith(("us", "ss")):
            yield (*pieces[:-1], end[:-1])
        elif end.endswith("y") and end[-2] not in "aeiou":
            yield (*pieces[:-1], end[:-1] + "ies")
        elif not end.endswith("s"):
            yield (*pieces[:-1], end + "s")


def _prefix(tokens, phrases):
    for p in phrases:
        parts = tuple(p.split())
        if tokens[: len(parts)] == parts:
            return p, tokens[len(parts) :]
    return "", tokens


def _usable(value):
    return value.strip().casefold() not in _MISSING


def _checked(value):
    require(_SAFE.fullmatch(value) and value.isprintable(), "unsafe_value")
    return value


@dataclass(frozen=True)
class Column:
    name: str
    aliases: tuple[str, ...] = ()
    questions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Reference:
    source: RecordBook = field(repr=False)
    fields: tuple[int, ...]
    conditions: tuple[Condition, ...]
    rows: tuple[int, ...]
    pending: int | None = None


@dataclass(frozen=True)
class RecordPlan:
    action: Literal["answer", "clarify", "unavailable"]
    direct_reply: str
    cells: tuple[Cell, ...]
    state: Reference


@dataclass(frozen=True)
class Query:
    fields: tuple[int, ...]
    conditions: tuple[Condition, ...]
    short: bool
    plural: bool


def _index(pairs):
    groups = defaultdict(set)
    for phrase, position in pairs:
        if phrase and len(phrase) <= 12 and not set(phrase) <= _GENERIC:
            groups[phrase].add(position)
    return MappingProxyType({k: tuple(sorted(v)) for k, v in groups.items()})


@dataclass(frozen=True, init=False, eq=False)
class RecordBook:
    columns: tuple[Column, ...]
    rows: tuple[tuple[str, ...], ...]
    _tags: Mapping[Words, tuple[int, ...]] = field(repr=False)
    _items: Mapping[Words, tuple[Cell, ...]] = field(repr=False)
    _max_length: int = field(repr=False)

    def __init__(self, columns: Sequence[Column], rows: Sequence[Sequence[str]]):
        if not 1 <= len(columns) <= 32 or not 1 <= len(rows) <= 256:
            raise ValueError("Expected a bounded nonempty table")
        if any(
            len(r) != len(columns) or any(not isinstance(v, str) or len(v) > 2048 for v in r) for r in rows
        ):
            raise ValueError("Expected rectangular text records")
        labels = tuple(columns)
        values = tuple(tuple(v.strip() for v in r) for r in rows)
        tags = _index(
            (pattern, i)
            for i, c in enumerate(labels)
            for label in (c.name, *c.aliases)
            for pattern in _forms(label)
        )
        items = _index(
            (words(v), (i, j))
            for i, r in enumerate(values)
            for j, v in enumerate(r)
            if _usable(v) and len(v) <= 72
        )
        object.__setattr__(self, "columns", labels)
        object.__setattr__(self, "rows", values)
        object.__setattr__(self, "_tags", tags)
        object.__setattr__(self, "_items", items)
        object.__setattr__(self, "_max_length", max(map(len, (*tags, *items)), default=0))

    def _match(self, tokens):
        for size in range(min(len(tokens), self._max_length), 0, -1):
            part = tokens[:size]
            columns = self._tags.get(part, ())
            values = self._items.get(part, ())
            if columns or values:
                require(not (columns and values), "field_or_value")
                ids = columns or tuple({j for _, j in values})
                require(len(ids) == 1, "column_ambiguity")
                return size, ids[0], bool(values)
        return 0, -1, False

    def _query(self, text, state):
        require(isinstance(text, str) and 1 <= len(text) <= 240, "input")
        text = text.strip().rstrip("?!.").strip()
        require(_PLAIN.fullmatch(text) and not re.search(r"\.\s", text), "unsupported_form")
        text = re.sub(r"(?i)\b(what|when|who|where|which)['’]s\b", r"\1 is", text)
        tokens = tuple(t for t in words(text) if t != ",")
        require(1 <= len(tokens) <= 48, "length")
        if tokens[-1] == "please":
            tokens = tokens[:-1]
        _, tokens = _prefix(tokens, _LEADS)
        correction, tokens = _prefix(tokens, _CORRECTIONS)
        if correction:
            require(state is not None, "unbound_correction")
        require(not set(tokens) & _NEGATIVE, "negation")
        again, tokens = _prefix(tokens, ("what about", "how about", "and", "also"))
        if again:
            require(state is not None, "unbound_followup")
        brief, tokens = _prefix(tokens, ("say only", "give me only", "only", "just"))
        request, tokens = _prefix(tokens, _REQUESTS)
        second, tokens = _prefix(tokens, ("only", "just"))
        short = bool(brief or second or tokens[-1:] == ("only",))
        if tokens[-1:] == ("only",):
            tokens = tokens[:-1]
        asked = bool(tokens[:1] and tokens[0] in _WH)
        require(tokens and (asked or request or short or state), "unbound_request")
        plural = request == "list" or tokens[:1] == ("all",)
        fields = []
        defaults = []
        criteria = {}
        link = ""
        while tokens:
            token = tokens[0]
            if token in _WH:
                require(not link or link == "and", "another_question")
                if token not in ("what", "which"):
                    wh = [j for j, c in enumerate(self.columns) if token in c.questions]
                    require(wh, "unknown_request")
                    defaults.extend(wh)
                link = token
                tokens = tokens[1:]
                continue
            if token == "all":
                plural = True
                tokens = tokens[1:]
                continue
            size, col, value = self._match(tokens)
            if size:
                if value:
                    require(col not in criteria, "conflicting_values")
                    criteria[col] = tokens[:size]
                else:
                    require(col not in fields, "repeated_field")
                    fields.append(col)
                link = "fact"
                tokens = tokens[size:]
                continue
            require(token in _LINKS or token in _POINTERS, "unbound_word")
            require(token not in _POINTERS or state or token == "it" and bool(criteria), "missing_reference")
            link = token
            tokens = tokens[1:]
        if fields and defaults:
            defaults = [
                j
                for j in defaults
                if not any(set(self.columns[j].questions) & set(self.columns[k].questions) for k in fields)
            ]
        fields = tuple(dict.fromkeys((*fields, *(j for j in defaults if j not in criteria))))
        if state is not None:
            prior = dict(state.conditions)
            if correction:
                require(
                    bool(criteria) and all(j in prior or j == state.pending for j in criteria),
                    "correction_scope",
                )
            if not fields:
                require(bool(criteria) and (again or correction or state.pending in criteria), "no_field")
                fields = state.fields
            if not criteria or again or correction or state.pending in criteria:
                criteria = {**prior, **criteria}
        require(1 <= len(fields) <= 3 and not (set(fields) & criteria.keys()), "requested_columns")
        require(not short or len(fields) == 1, "format")
        require(bool(criteria) or plural or state is not None, "subject")
        return Query(fields, tuple(sorted(criteria.items())), short, plural)

    def _name(self, j):
        return _checked(self.columns[j].name.replace("_", " "))

    def _clarification(self, request, indices):
        protected = {c for c, _ in request.conditions} | set(request.fields)
        best = None
        score = None
        for col in range(len(self.columns)):
            if col in protected:
                continue
            choices = Counter(self.rows[i][col] for i in indices)
            if len(choices) < 2 or not all(_usable(v) and _SAFE.fullmatch(v) for v in choices):
                continue
            criterion = (sum(n * n for n in choices.values()), col)
            if score is None or criterion < score:
                best = col
                score = criterion
        reply = "Which entry do you mean?"
        if best is not None:
            choices = list(dict.fromkeys(self.rows[i][best] for i in indices))
            lead = f"Which {self._name(best)} do you mean"
            reply = f"{lead}?"
            if len(choices) == 2 and all(len(v) <= 28 for v in choices):
                reply = f"{lead}, {_checked(choices[0])} or {_checked(choices[1])}?"
        state = Reference(self, request.fields, request.conditions, indices, best)
        return RecordPlan("clarify", reply, (), state)

    def _resolve(self, request):
        matching = set(range(len(self.rows)))
        for col, value in request.conditions:
            matching.intersection_update(i for i, j in self._items[value] if col == j)
        indices = tuple(sorted(matching))
        state = Reference(self, request.fields, request.conditions, indices)
        require(not request.short or len(indices) == 1, "format")
        if not indices:
            return RecordPlan("unavailable", "I don't see an entry matching those details.", (), state)
        if len(indices) > 1 and not request.plural:
            return self._clarification(request, indices)
        require(len(indices) * len(request.fields) <= 5, "long_list")
        cells = tuple((i, j) for i in indices for j in request.fields)
        values = []
        for i, j in cells:
            v = self.rows[i][j]
            if not _usable(v):
                require(not request.short, "format")
                reply = f"I don't have the {self._name(j)} for that entry."
                return RecordPlan("unavailable", reply, (), state)
            values.append(_checked(v))
        if request.short:
            require(len(values) == 1, "format")
            reply = values[0]
        elif len(request.fields) == 1:
            reply = ", ".join(values).rstrip(".") + "."
        else:
            require(len(indices) == 1, "multiple_rows")
            reply = " ".join(
                f"The {self._name(j)} is {v.rstrip('.')}." for (_, j), v in zip(cells, values, strict=True)
            )
        require(len(reply) <= 180, "length")
        return RecordPlan("answer", reply, cells, state)


def plan_records(
    text: str,
    *,
    book: RecordBook,
    state: Reference | None = None,
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
) -> RecordPlan | None:
    if not final or uncertain or len(alternatives) > 8 or state is not None and state.source is not book:
        return None
    try:
        request = book._query(text, state)
        if any(book._query(alt, state) != request for alt in alternatives):
            return None
        return book._resolve(request)
    except Unsupported:
        return None
