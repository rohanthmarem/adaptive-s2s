from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType
from typing import Literal

from .reasoning_program import require
from .reasoning_quantity import Unsupported

Tokens = tuple[str, ...]
Values = tuple[str | None, ...]
_SURFACE = re.compile(r"[\w -]{1,48}")
_INPUT = re.compile(r"[\w '-]{1,240}")
_BEGIN = (
    "no i meant",
    "sorry i meant",
    "i meant",
    "i mean",
    "actually",
    "make that",
    "change it to",
    "i would prefer",
    "id prefer",
    "i prefer",
    "ill take",
    "let's go with",
    "how about",
    "what about",
    "i would like",
    "id like",
    "i need",
    "i want",
    "it should be",
    "it should",
    "please",
)
_SEARCH = (
    "i am looking for",
    "im looking for",
    "looking for",
    "find me",
    "find",
    "to find",
    "show me",
    "can you find",
    "could you find",
    "can you recommend",
    "could you recommend",
    "can i get",
    "could i get",
    "can i have",
    "could i have",
    "i would like to find",
    "would you recommend",
    "is there",
    "do you have",
)
_ANY = (
    "i have no preference",
    "no preference",
    "i do not care",
    "i dont care",
    "do not care",
    "dont care",
    "it does not matter",
    "it doesnt matter",
    "doesnt matter",
    "does not matter",
    "anything",
    "any",
)
_LINKS = frozenset(["the", "a", "an", "for", "in", "with", "at", "of", "to", "on", "and", "that", "about"])
_BOUNDARY = frozenset(("uh", "um", "ah", "er", "please"))
_BLOCK = frozenset(
    [
        "except",
        "never",
        "before",
        "after",
        "only",
        "instead",
        "cancel",
        "unless",
        "wait",
        "dont",
        "wrong",
        "stop",
        "if",
        "but",
        "without",
    ]
)
_SWITCH = (
    ("no", "i", "meant"),
    ("sorry", "i", "meant"),
    ("i", "mean"),
    ("make", "that"),
    ("actually",),
)
_REVIEW = (
    "what did i ask for",
    "what have i chosen",
    "what did i choose",
    "what are my preferences",
    "what do you have so far",
)
_MISSING = ("what do you still need", "what else do you need", "whats missing", "what is missing")
_WANT = ("what was my", "what is my", "remind me of my", "just my", "only my", "what", "which")


def _tokens(s):
    return tuple(s.casefold().replace("’", "").replace("'", "").replace("-", " ").split())


def _clean(text):
    require(isinstance(text, str) and 0 < len(text) <= 240, "input")
    raw = text.strip().rstrip(".?!").strip().replace("’", "'").replace(",", " ")
    require(_INPUT.fullmatch(raw), "multiple_clauses")
    words = _tokens(raw)
    require(0 < len(words) <= 48, "length")
    while words and words[0] in _BOUNDARY:
        words = words[1:]
    while words and words[-1] in _BOUNDARY:
        words = words[:-1]
    require(words, "empty")
    return words


@lru_cache(maxsize=16)
def _phrases(options):
    return tuple((text, _tokens(text)) for text in options)


def _prefix(words, options):
    for text, tokens in _phrases(options):
        if tokens == words[: len(tokens)]:
            return text, words[len(tokens) :]
    return "", words


@dataclass(frozen=True)
class Facet:
    name: str
    values: tuple[str, ...]
    names: tuple[str, ...] = ()
    aliases: tuple[tuple[str, str], ...] = ()
    links: tuple[str, ...] = ()


def _add(index, phrase, item):
    if not _SURFACE.fullmatch(phrase) or not _tokens(phrase):
        raise ValueError("Expected a plain nonempty phrase")
    index[_tokens(phrase)].add(item)


@dataclass(frozen=True, init=False, eq=False)
class PreferenceForm:
    facets: tuple[Facet, ...]
    _lexicon: Mapping[Tokens, frozenset[tuple[str, int, str]]] = field(repr=False)
    _longest: int = field(repr=False)

    def __init__(self, facets: Sequence[Facet], subjects: Sequence[str] = ()):
        if not 1 <= len(facets) <= 8 or len({f.name.casefold() for f in facets}) != len(facets):
            raise ValueError("Expected one to eight unique preference fields")
        index = defaultdict(set)
        for i, f in enumerate(facets):
            if not 1 <= len(f.values) <= 512:
                raise ValueError("Expected bounded choices")
            for v in f.values:
                _add(index, v, ("value", i, v))
            for text, v in f.aliases:
                if v not in f.values:
                    raise ValueError("Alias refers to an unknown value")
                _add(index, text, ("value", i, v))
            for label in (f.name, *f.names):
                _add(index, label, ("field", i, ""))
            for link in f.links:
                _add(index, link, ("link", i, ""))
        for word in subjects:
            _add(index, word, ("subject", -1, ""))
        object.__setattr__(self, "facets", tuple(facets))
        object.__setattr__(
            self, "_lexicon", MappingProxyType({key: frozenset(v) for key, v in index.items()})
        )
        object.__setattr__(self, "_longest", max(map(len, index)))

    def _match(self, tokens):
        for n in range(min(len(tokens), self._longest), 0, -1):
            found = self._lexicon.get(tokens[:n])
            if found:
                return n, found
        return 0, ()

    def question_focus(self, prompt: str) -> int | None:
        if not isinstance(prompt, str) or not prompt.rstrip().endswith("?") or len(prompt) > 320:
            return None
        question = re.split(r"[.?!]", prompt.strip()[:-1])[-1]
        tokens = _tokens(re.sub(r"[^\w’'-]+", " ", question))
        if tokens[:1] not in (("what",), ("which",), ("would",), ("do",), ("any",)):
            return None
        mentions = set()
        while tokens:
            n, found = self._match(tokens)
            mentions.update(i for kind, i, v in found if kind == "field")
            tokens = tokens[n or 1 :]
        return next(iter(mentions)) if len(mentions) == 1 else None


@dataclass(frozen=True)
class Preferences:
    form: PreferenceForm = field(repr=False)
    values: Values
    pending: int | None = None


@dataclass(frozen=True)
class PreferencePlan:
    action: Literal["acknowledge", "observe", "clarify", "readback"]
    direct_reply: str | None
    state: Preferences
    evidence: tuple[tuple[int, str], ...] = ()


def _readback(tokens, prior):
    form = prior.form
    if " ".join(tokens) in _MISSING:
        missing = [f.name for f, v in zip(form.facets, prior.values, strict=True) if v is None]
        return PreferencePlan(
            "readback",
            "I still need your preference for " + ", ".join(missing) + "."
            if missing
            else "I have a preference for every field.",
            prior,
        )
    if " ".join(tokens) in _REVIEW:
        notes = [
            f"{f.name} is {value or 'open'}"
            for f, value in zip(form.facets, prior.values, strict=True)
            if value is not None
        ]
        text = "Your " + ", ".join(notes) + "." if notes else "I don't have any preferences from you yet."
        require(len(text) <= 180, "too_long")
        return PreferencePlan("readback", text, prior)
    lead, rest = _prefix(tokens, _WANT)
    if lead:
        n, found = form._match(rest)
        if not found or len(found) != 1:
            return None
        kind, i, _ = next(iter(found))
        if kind != "field":
            return None
        suffix = rest[n:]
        if lead in ("what", "which"):
            if suffix not in (("did", "i", "ask", "for"), ("did", "i", "choose"), ("did", "i", "say")):
                return None
        elif suffix:
            return None
        value = prior.values[i]
        if value is None:
            if lead.startswith(("just", "only")):
                return None
            reply = f"I don't have your preference for {form.facets[i].name} yet."
        else:
            reply = value or "No preference"
            if not lead.startswith(("just", "only")):
                reply += "."
        return PreferencePlan("readback", reply, prior)
    return None


def _assign(words, form, focus):
    _, rest = _prefix(words, _BEGIN)
    search, rest = _prefix(rest, _SEARCH)
    unconstrained, rest = _prefix(rest, _ANY)
    fields = set()
    changes = {}
    need = None
    while rest:
        if changes and not unconstrained and (rest[0] == "and" or rest[0] == "any"):
            rhs = rest[1:] if rest[0] == "and" else rest
            require(rhs and need is None and fields <= changes.keys(), "open_field")
            further, new_search = _assign(rhs, form, None)
            require(further and not changes.keys() & further.keys(), "unclear_combination")
            return {**changes, **further}, bool(search or new_search)
        n, found = form._match(rest)
        if found:
            require(len(found) == 1, "overlap")
            kind, i, v = next(iter(found))
            if kind == "value":
                require(need is None or need == i, "scope")
                require(i not in changes or changes[i] == v, "conflict")
                changes[i] = v
                need = None
            elif kind == "field":
                fields.add(i)
            elif kind == "link":
                require(need is None, "missing_target")
                need = i
            rest = rest[n:]
        else:
            require(rest[0] in _LINKS and rest[0] not in _BLOCK and len(rest) > 1, "unbound_modifier")
            rest = rest[1:]
    require(need is None, "missing_value")
    if unconstrained:
        require(not changes and len(fields) <= 1, "unclear_preference")
        target = next(iter(fields), focus)
        if target is None:
            return None, False
        changes[target] = ""
    require(changes and fields <= changes.keys(), "unbound_field")
    return changes, bool(search)


def _parse(text, prior, focus):
    tokens = _clean(text)
    if review := _readback(tokens, prior):
        return review
    form = prior.form
    for i in range(1, len(tokens)):
        if any(tokens[i : i + len(k)] == k for k in _SWITCH):
            original, previous_search = _assign(tokens[:i], form, focus)
            updated, search = _assign(tokens[i:], form, focus)
            search = search or previous_search
            require(
                original and updated and len(updated) == 1 and updated.keys() <= original.keys(),
                "unclear_revision",
            )
            changes = {**original, **updated}
            break
    else:
        changes, search = _assign(tokens, form, focus)
    if changes is None:
        return PreferencePlan(
            "clarify", "Which preference do you want to leave open?", Preferences(form, prior.values)
        )
    values = list(prior.values)
    notes = []
    for i, v in changes.items():
        values[i] = v
        name = form.facets[i].name
        notes.append(f"{v} for {name}" if v else f"no preference for {name}")
    pending = next((i for i, v in enumerate(values) if v is None), None)
    new = Preferences(form, tuple(values), None if search else pending)
    evidence = tuple(sorted(changes.items()))
    if search:
        return PreferencePlan("observe", None, new, evidence)
    reply = "I heard " + ", ".join(notes) + "."
    if pending is not None:
        reply += f" What {form.facets[pending].name} would you prefer?"
    require(len(reply) <= 180, "too_long")
    return PreferencePlan("acknowledge", reply, new, evidence)


def plan_preferences(
    text: str,
    *,
    form: PreferenceForm,
    state: Preferences | None = None,
    focus: int | None = None,
    use_pending: bool = True,
    final: bool = True,
    uncertain: bool = False,
    alternatives: Sequence[str] = (),
) -> PreferencePlan | None:
    if not final or uncertain or len(alternatives) > 8 or state and state.form is not form:
        return None
    prior = state or Preferences(form, (None,) * len(form.facets))
    if len(prior.values) != len(form.facets):
        return None
    if any(v not in (None, "") and v not in f.values for v, f in zip(prior.values, form.facets, strict=True)):
        return None
    if focus is None and use_pending:
        focus = prior.pending
    if focus is not None and not 0 <= focus < len(form.facets):
        return None
    try:
        result = _parse(text, prior, focus)
        if any(_parse(alt, prior, focus) != result for alt in alternatives):
            return None
        return result
    except Unsupported:
        return None
