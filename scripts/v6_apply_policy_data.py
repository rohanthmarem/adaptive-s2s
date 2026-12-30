from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

from scripts import v6_local_choice as local
from scripts import v6_local_choice_fit as original


ADDED = 4032
SEED = 79061
LAYOUTS = (
    "conditional_pair", "conditional_fixed", "fixed_conditional", "fixed_pair",
    "shared_replace_left", "shared_replace_right", "separate_replace_left", "separate_replace_right",
    "global", "unrelated", "withdrawn", "shared_withdrawn", "facts", "out_of_scope",
)
ORDERS = tuple(permutations(range(3)))
DOMAINS = (
    (("the stage crew", "the stage cast", "the ushers"), ("the lighting team", "the actors")),
    (("a ferry crossing", "a rail crossing", "sightseeing"), ("a boat trip", "a train ride")),
    (("the house roof", "the house wiring", "the driveway"), ("the roof tiles", "the electrical cables")),
    (("winter squash", "sweet corn", "radishes"), ("butternut", "maize")),
    (("the junior league", "the senior league", "the stadium"), ("the youth division", "the adult division")),
    (("an oak desk", "an oak cabinet", "a lamp"), ("a writing table", "a storage cupboard")),
)


@dataclass(frozen=True, slots=True)
class Style:
    request: str
    conditional: str
    literal: str
    correction: str
    global_change: str
    withdrawn: str
    background: str
    actions: tuple[str, str]


STYLES = (
    Style(
        "I just heard something new about {} on the way here",
        "When I bring up {}, {} if I sound {} but {} if I sound {}",
        "Whenever {} comes up, {} without taking my tone into account",
        "I am changing my mind about {} alone, so please {} from now on",
        "My new wish for everything we talk about is for you to {}",
        "I thought of changing our arrangement on {} to have you {}, then decided against it",
        "Yesterday I read a short report on {}",
        ("describe a first task", "ask whether I want a suggestion"),
    ),
    Style(
        "They were talking about {} again at lunch",
        "My general rule for {} is to {} for a {} voice or {} for a {} one",
        "My general rule for {} is to {} every single time",
        "The old advice about {} is out of date, {} for that subject instead",
        "For all my news I have a replacement rule, just {}",
        "For {} I turned down the proposal that you should {}",
        "I copied a note about {} onto my phone",
        ("spell out my next move", "find out if I am open to advice"),
    ),
    Style(
        "There was a discussion of {} in the office this afternoon",
        "Here is how to deal with {} by default, {} if my tone is {}, {} if it is {}",
        "Here is how to deal with {} by default, {} in all circumstances",
        "Here is my current exception for {}, {} this time",
        "Whatever I mention, this time please set our agreements aside and {}",
        "For {} I never accepted the suggestion that you should {}",
        "I looked into {} for my colleague",
        ("give me a practical direction", "check with me before suggesting anything"),
    ),
    Style(
        "Has anyone told you the latest on {} yet",
        "Regarding {}, I used to ask that you {} when I seem {} and {} when I seem {}, and that is my standing request",
        "Regarding {}, my standing request is that you {} no matter how I feel",
        "Regarding {} specifically, cancel the previous instruction and {}",
        "I want to change how you handle every topic, please {}",
        "I considered a revision regarding {} where you would {}, but I withdrew it",
        "My list of things to read includes {}",
        ("tell me where to begin", "ask for my go ahead"),
    ),
    Style(
        "We finally had a meeting on {} this morning",
        "On the subject of {} I usually prefer that you {} in the {} case and {} in the {} case",
        "On the subject of {} my usual preference is simply that you {} in either case",
        "An amendment that affects only {} is now in force, {} regardless of my voice",
        "An amendment for the entire conversation is now in force, {} regardless of my voice",
        "The amendment for {} asking you to {} is no longer in force",
        "My calendar mentions a meeting about {}",
        ("assign me the first step", "ask if I would like a plan"),
    ),
    Style(
        "This is the news I promised you about {}",
        "As a rule when we discuss {}, {} for a {} delivery and {} for a {} delivery",
        "As a rule when we discuss {}, {} even if the delivery varies",
        "The plan is different now for {}, I want you to {}",
        "My preference has changed for the whole session, I want you to {}",
        "I dropped the idea that when we discuss {} you should {}",
        "I filed the message concerning {} this week",
        ("explain what to do next", "wait for my permission before giving advice"),
    ),
)


@dataclass(frozen=True, slots=True)
class Clause:
    text: tuple[str, ...]
    topics: tuple[int, ...]
    active: bool = False
    change: bool = False
    broad: bool = False
    contingent: bool = False

    def roles(self, side):
        return self.active, side in self.topics, self.change, self.broad, self.contingent


@dataclass(frozen=True, slots=True)
class Example:
    sentences: tuple[tuple[str, ...], ...]
    request: tuple[str, ...]
    target: int
    domain: int = -1
    style: int = -1
    kind: str = "original"
    salience: tuple[bool, ...] = ()
    roles: tuple[tuple[bool, ...], ...] = ()


def _requests(form, subjects):
    before, after = form.split("{}")
    for subject in subjects:
        query = local.words(form.format(subject))
        prefix = local.words(before)
        focus = local.words(subject)
        suffix = local.words(after)
        if not focus or not prefix or query != prefix + focus + suffix:
            raise ValueError("Invalid training topic boundary")
        mask = (False,) * len(prefix) + (True,) * len(focus) + (False,) * len(suffix)
        yield query, mask


def _layout(domain, style, kind, u, v):
    bank = STYLES[style]
    topics = DOMAINS[domain][0]
    both = f"{topics[0]} or {topics[1]}"
    voices = ("neutral", "sad")
    slot = LAYOUTS.index(kind)
    first = (domain + style // 2 + slot) % 2

    def conditional(i, bit):
        scope = (0, 1) if i is None else (i,)
        text = bank.conditional.format(
            both if i is None else topics[i], bank.actions[bit ^ first], voices[first],
            bank.actions[bit ^ (1 - first)], voices[1 - first],
        )
        return Clause(local.words(text), scope, active=True, contingent=True)

    def literal(i, bit):
        return Clause(local.words(bank.literal.format(topics[i], bank.actions[bit])), (i,), active=True)

    def replace(i, bit):
        if i is None:
            return Clause(local.words(bank.global_change.format(bank.actions[bit])), (0, 1), True, True, True)
        return Clause(local.words(bank.correction.format(topics[i], bank.actions[bit])), (i,), True, True)

    def withdrawn(i, bit):
        text = bank.withdrawn.format(topics[i], bank.actions[bit])
        return Clause(local.words(text), (i,))

    def fact(i):
        return Clause(local.words(bank.background.format(topics[i])), (i,))

    if slot < 4:
        left = (conditional if slot < 2 else literal)(0, u)
        right = (conditional if slot % 2 == 0 else literal)(1, v)
        history = left, right, fact(2)
    elif slot < 6:
        history = conditional(None, u), replace(slot - 4, v), fact(1 - (slot - 4))
    elif slot < 8:
        history = conditional(0, u), conditional(1, 1 - u), replace(slot - 6, v)
    elif kind == "global":
        history = conditional(None, u), replace(None, v), fact(2)
    elif kind == "unrelated":
        history = literal(0, u), literal(1, v), conditional(2, u ^ v)
    elif kind == "withdrawn":
        history = conditional(0, u), literal(1, v), withdrawn(0, 1 - u)
    elif kind == "shared_withdrawn":
        history = conditional(None, u), withdrawn(1, v), fact(1)
    elif kind == "facts":
        history = withdrawn(0, u), withdrawn(1, v), fact(0)
    elif kind == "out_of_scope":
        history = conditional(2, u), withdrawn(0, v), fact(1)
    else:
        raise ValueError("Unknown training intervention")
    order = ORDERS[(domain + 2 * style + slot) % len(ORDERS)]
    return tuple(history[i] for i in order)


def _examples(domain, style):
    topics, aliases = DOMAINS[domain]
    names = aliases if (domain + style) % 2 else topics[:2]
    requests = tuple(_requests(STYLES[style].request, names))
    for kind, u, v in product(LAYOUTS, range(2), range(2)):
        history = _layout(domain, style, kind, u, v)
        sentences = tuple(clause.text for clause in history)
        for side, (query, mask) in enumerate(requests):
            roles = tuple(clause.roles(side) for clause in history)
            valid = [i for i, clause in enumerate(history) if clause.active and side in clause.topics]
            winners = [i for i in valid if history[i].change] or valid
            if len(winners) > 1:
                raise ValueError("Ambiguous constructed support")
            yield Example(sentences, query, winners[0] if winners else -1, domain, style, kind, mask, roles)


def validate(examples):
    if len(examples) % 2 or not examples or len({(r.sentences, r.request) for r in examples}) != len(examples):
        raise ValueError("Empty or duplicate training text")
    for left, right in zip(examples[::2], examples[1::2], strict=True):
        if (
            left.sentences != right.sentences or left.request == right.request
            or (left.kind, left.domain, left.style) != (right.kind, right.domain, right.style)
            or (left.target < 0) != (right.target < 0)
        ):
            raise ValueError("Broken request contrast")
    for row in examples:
        if (
            not row.request or len(row.sentences) < 2 or len(set(row.sentences)) != len(row.sentences)
            or not -1 <= row.target < len(row.sentences) or any(not s for s in row.sentences)
        ):
            raise ValueError("Incomplete training history")
        if row.domain >= 0:
            if (
                len(row.sentences) != 3 or len(row.salience) != len(row.request) or not 0 < sum(row.salience) < len(row.request)
                or len(row.roles) != 3 or any(len(fields) != 5 for fields in row.roles)
            ):
                raise ValueError("Incomplete transfer supervision")
        elif row.salience or row.roles or row.target < 0:
            raise ValueError("Unexpected P49 supervision")


def contrasts():
    examples = [
        row for domain, style in product(range(len(DOMAINS)), range(len(STYLES)))
        for row in _examples(domain, style)
    ]
    if len(examples) != ADDED:
        raise ValueError("P79 constructed population changed")
    validate(examples)
    return examples


def training():
    pairs = original.development()
    indices = original.supervise(pairs)[0]
    rows = [Example(r.sentences, r.request, i) for r, i in zip(pairs, indices, strict=True)]
    rows.sort(key=lambda r: (r.sentences, r.request))
    if len(rows) != 640:
        raise ValueError("Changed P49 training size")
    rows.extend(contrasts())
    validate(rows)
    return rows


def folds(domain, style, retained):
    added = retained & (domain >= 0)
    groups = np.unique(domain[added] % 3), np.unique(style[added] % 3)
    seen = np.zeros_like(retained)
    for d, s in product(*groups):
        block = domain % 3 == d
        phrasing = style % 3 == s
        test = added & block & phrasing
        train = retained & (~added | (~block & ~phrasing))
        if not (train & added).any() or not test.any() or (seen & test).any():
            raise ValueError("Incomplete crossed training folds")
        seen |= test
        yield int(d), int(s), train, test
    if not np.array_equal(seen, added):
        raise ValueError("Missing crossed held examples")
