from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import NamedTuple

from spoken_reasoning_numbers import parse


def vocabulary(words):
    return frozenset(words.split())


HEDGES = vocabulary(
    "maybe perhaps possibly probably might may could suppose reckon imagine guess believe "
    "think possible plausible feasible doable workable conceivable acceptable reasonable "
    "option possibility alternative"
)
GRAMMAR = HEDGES | vocabulary(
    "i it this that these those a an the my me we us one something for like to as at all "
    "so be been is are was were s d m would can seems seem sounds sound feels feel looks "
    "look appears appear see work works do does suit suits fine okay ok good great right "
    "enough fair nice sensible pretty quite rather just almost about very really actually "
    "well still um uh hm hmm mm er ah"
)
AUXILIARY = vocabulary("is are was were can could would should may might do does")
CANDIDATES = ("recap", "defer")


class Evidence(NamedTuple):
    old: tuple[str, ...]
    values: tuple[tuple[str, ...], tuple[str, ...]]
    hits: tuple[bool, bool]
    overlap: tuple[float, float]


@dataclass(frozen=True)
class Context:
    roles: tuple[str, str]
    reliable: bool
    nonbinding: bool
    lexical: Evidence
    semantic: Evidence
    changed: int | None
    surface: int | None

    @property
    def eligible(self):
        return self.reliable and self.nonbinding and self.changed is not None


def soft_reply(text):
    words = re.findall(r"[a-z]+", text.lower())
    while words and words[0] in {"um", "uh", "hm", "hmm", "mm", "er", "ah", "well"}:
        words.pop(0)
    return bool(
        words
        and len(words) <= 16
        and words[0] not in AUXILIARY
        and re.fullmatch(r"[a-zA-Z ,.'’…-]+", text)
        and not re.search(r"\bdo (it|that|this)\b", " ".join(words))
        and set(words) <= GRAMMAR
        and HEDGES.intersection(words)
    )


def evidence(old, fields, normalize):
    before = normalize(old)
    terms = tuple(normalize(t) for t in fields)
    hits = tuple(
        bool(t)
        and any(before[i : i + len(t)] == t for i in range(len(before) - len(t) + 1))
        for t in terms
    )
    overlap = tuple(
        len(set(t).intersection(before)) / max(1, len(set(t))) for t in terms
    )
    return Evidence(before, terms, hits, overlap)


def surface_tokens(text):
    return tuple(re.findall(r"\d+(?::\d+|\.\d+)?|[a-z]+|\$", text.casefold()))


def normalized(text):
    units = re.sub(r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\b", r"\1 dollars", text)
    return parse(units).words


def unique_change(e):
    if sum(e.hits) != 1:
        return None
    stable = e.hits.index(True)
    if len(e.old) <= len(e.values[stable]) + 1:
        return None
    return 1 - stable


def grounded(e):
    candidate = unique_change(e)
    if candidate is None:
        return None
    target = e.values[candidate]
    if not target or any(w.startswith("invalid:") for w in e.old + target):
        return None
    kind = target[0].partition(":")[0]
    if len(target) == 1 and kind in {"clock", "dollar", "time"}:
        prefix = kind + ":"
        previous = sorted({token for token in e.old if token.startswith(prefix)})
        current = sorted(
            {token for t in e.values for token in t if token.startswith(prefix)}
        )
        if len(current) != len(previous) or not set(previous).difference(current):
            return None
        if len(current) > 1 and (
            kind != "clock"
            or sum(old == new for old, new in zip(previous, current, strict=True)) != 1
        ):
            return None
    return candidate


def analyze(body):
    fields = body["fields"]
    if len(fields) != 2 or len({role for role, _ in fields}) != 2:
        raise ValueError("Expected two named terms")
    roles, values = zip(*sorted(fields), strict=True)
    if any(role in CANDIDATES or not re.fullmatch("[a-z_]+", role) for role in roles):
        raise ValueError("Invalid role")
    reliable = (
        body["read_only"] is True
        and body["reliable"] is True
        and all(value and value in body["current"] for value in values)
    )
    lexical = evidence(body["prior"], values, surface_tokens)
    semantic = evidence(body["prior"], values, normalized)
    return Context(
        roles,
        reliable,
        soft_reply(body["reaction"]),
        lexical,
        semantic,
        grounded(semantic),
        unique_change(lexical),
    )


def cues(ctx, score, *, interaction=True):
    doubt = (4 - score) / 3
    output = []
    for field in (0, 1):
        alignment = float(ctx.semantic.hits[1 - field]) - float(
            ctx.semantic.hits[field]
        )
        surface = ctx.lexical.overlap[1 - field] - ctx.lexical.overlap[field]
        output.append(
            (
                1.0,
                doubt,
                alignment,
                surface,
                doubt * alignment if interaction else 0.0,
                doubt * surface if interaction else 0.0,
                float(not ctx.nonbinding),
                float(ctx.changed is None),
                float(not ctx.reliable),
            )
        )
    return output


def vote(ctx, score, weights, *, interaction=True):
    if score is None or not 1 <= score <= 7:
        return None, -math.inf
    first, second = (
        math.sumprod(weights, x) for x in cues(ctx, score, interaction=interaction)
    )
    if first == second:
        return None, -math.inf
    return int(second > first), max(first, second)


def choose(ctx, vote, margin, *, guarded=True):
    if not ctx.reliable or (guarded and not ctx.eligible):
        return "defer"
    index, strength = vote
    if (
        index is not None
        and strength > margin
        and (not guarded or index == ctx.changed)
    ):
        return ctx.roles[index]
    return "recap"


def ask_if(ctx, doubt, *, surface=False, open_scope=False):
    index = ctx.surface if surface else ctx.changed
    if not ctx.reliable or not (ctx.nonbinding or open_scope) or index is None:
        return "defer"
    return ctx.roles[index] if doubt else "recap"


def render(body, answer):
    if answer == "defer":
        return ""
    if body["read_only"] is not True or body["reliable"] is not True:
        raise ValueError("Unsafe completion")
    terms = sorted(body["fields"], key=lambda pair: body["current"].index(pair[1]))
    if answer == "recap":
        return (
            "The current option has "
            + " and ".join(f"{name.replace('_', ' ')} {value}" for name, value in terms)
            + "."
        )
    value = dict(terms)[answer]
    return f"Is the {answer.replace('_', ' ')}, {value}, the part you want to revisit?"


def plan(body, certainty, weights, margin):
    try:
        ctx = analyze(body)
        action = choose(ctx, vote(ctx, certainty, weights), margin)
        return action, render(body, action)
    except (KeyError, TypeError, ValueError):
        return "defer", ""
