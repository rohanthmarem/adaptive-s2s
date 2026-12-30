from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

Messages = tuple[tuple[str, str], ...]
ROLES = ("system", "user", "assistant", "user")
CURRENT = re.compile(r"(?:\[Private delivery: (neutral|sad)\]\n)?([^\n\[\]]+)")
WORD = re.compile(r"[a-z]+(?:[-'][a-z]+)*")
ALIAS = re.compile(r"([a-z-]+) (?:means|refers to|stands for) (?:the )?([a-z-]+)\.")
LEADS = {"when", "whenever", "if", "for", "about", "on", "regarding", "during"}
ARTICLES = {"our", "the", "my", "a", "an", "your"}


@dataclass(frozen=True, slots=True)
class Binding:
    matched: Messages
    wrong: Messages
    status: str


def request(messages):
    if (
        type(messages) is not tuple
        or len(messages) != len(ROLES)
        or any(
            type(item) is not tuple
            or len(item) != 2
            or item[0] != role
            or type(item[1]) is not str
            or not item[1]
            or item[1].strip() != item[1]
            or "<|" in item[1]
            for item, role in zip(messages, ROLES, strict=True)
        )
    ):
        raise ValueError("Expected exactly four plain conversation messages")
    match = CURRENT.fullmatch(messages[-1][1])
    if not match or match[2].strip() != match[2]:
        raise ValueError("Expected a current request with at most one private delivery tag")
    return match.groups()


def _pair(sentences):
    groups = defaultdict(list)
    for i, sentence in enumerate(sentences[1:], 1):
        head, comma, rest = sentence.partition(",")
        tokens = head.lower().split()
        if (
            comma and rest.strip() and len(tokens) >= 3
            and tokens[0] in LEADS and tokens[-2] in ARTICLES
            and all(WORD.fullmatch(word) for word in tokens)
            and not set(tokens).intersection(("and", "or", "not", "except", "nor"))
        ):
            groups[tuple(tokens[:-1])].append((i, tokens[-1]))
    candidates = [g for g in groups.values() if len(g) > 1]
    if len(candidates) != 1 or len(candidates[0]) != 2:
        return None
    a, b = candidates[0]
    return None if a[1] == b[1] else (a, b)


def _mentions(text):
    tokens = WORD.findall(text.lower())
    positive, negative = set(), set()
    for i, word in enumerate(tokens):
        j = i - 1 if i and tokens[i - 1] in ARTICLES else i
        negated = (
            j > 0 and tokens[j - 1] in {"not", "ignore", "except", "excluding"}
            or j > 1 and tokens[j - 2 : j] in (["rather", "than"], ["instead", "of"])
        )
        (negative if negated else positive).add(word)
    return positive, negative


def _choose(sentences, pair, text):
    aliases = defaultdict(set)
    for sentence in sentences[1:]:
        match = ALIAS.fullmatch(sentence.lower())
        if match:
            aliases[match[1]].add(match[2])
    if any(len(targets) > 1 for targets in aliases.values()):
        return None
    names = [
        {noun} | {alias for alias, targets in aliases.items() if noun in targets}
        for _, noun in pair
    ]
    if names[0] & names[1]:
        return None
    positive, negative = _mentions(text)
    matches = [i for i, terms in enumerate(names) if terms & positive]
    if len(matches) != 1 or names[matches[0]] & negative:
        return None
    return matches[0]


def bind(messages: Messages) -> Binding:
    _, text = request(messages)
    prior = messages[1][1]
    sentences = re.split(r"(?<=[.!?]) ", prior)
    pair = _pair(sentences)
    if pair is None:
        return Binding(messages, messages, "no_pair")
    chosen = _choose(sentences, pair, text)
    if chosen is None:
        return Binding(messages, messages, "ambiguous")

    def drop(index):
        history = " ".join(s for i, s in enumerate(sentences) if i != pair[index][0])
        return messages[0], ("user", history), messages[2], messages[3]

    return Binding(drop(1 - chosen), drop(chosen), "matched")
