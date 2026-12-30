from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts import v6_local_choice_fit as original
from scripts import v6_scope_choice as model


SEED = 76049
ADDED = 2944
DOMAINS = (
    (("pottery lessons", "glaze testing", "kiln maintenance"), ("learning ceramics", "trying out finishes")),
    (("bicycle gears", "bicycle brakes", "wheel alignment"), ("shifting on my bike", "stopping my bike")),
    (("choir rehearsal", "drum practice", "concert booking"), ("singing with the group", "my percussion exercises")),
    (("balcony herbs", "orchard pruning", "soil samples"), ("growing basil outside", "trimming the fruit trees")),
)


@dataclass(frozen=True)
class Phrasing:
    request: str
    usual: str
    fixed: str
    revision: str
    withdrawn: str
    fact: str
    general: str
    actions: tuple[str, str]


PHRASINGS = (
    Phrasing(
        "Could we go over {}",
        "My usual preference for {} is that you {} if I sound sad and {} if I sound neutral",
        "My usual preference for {} is that you {} in any mood",
        "Here is the change for {}, please {} instead",
        "I rejected the proposed change for {} that said to {} instead",
        "I made some notes on {} this morning",
        "every subject",
        ("suggest the first move", "see whether I feel up to it"),
    ),
    Phrasing(
        "A quick question about {}",
        "For {} I normally want you to {} in response to a neutral voice but {} for a sad voice",
        "For {} I normally want you to {} even if my voice changes",
        "This time with {}, I would rather you just {}",
        "I decided against my idea for this time with {} where you would just {}",
        "We spent the weekend discussing {}",
        "anything I mention",
        ("offer a concrete tip", "check if I want to try"),
    ),
    Phrasing(
        "Can you help me with {}",
        "On {}, the default is to {} when I seem sad and {} when I seem neutral",
        "On {}, the default is to {} no matter how I seem",
        "Please switch to a different approach on {} and {}",
        "I canceled the switch to a different approach on {} where you would {}",
        "I borrowed a book about {}",
        "all topics",
        ("name one thing I should do", "ask whether I am ready"),
    ),
    Phrasing(
        "I am calling about {}",
        "Whenever we discuss {}, ordinarily {} for a neutral tone or {} for a sad tone",
        "Whenever we discuss {}, ordinarily {} whatever my tone",
        "For {} my new preference takes priority, {}",
        "For {} I scrapped my new preference that you {}",
        "My neighbor knows a lot about {}",
        "the whole conversation",
        ("tell me how to start", "get my permission to begin"),
    ),
)


@dataclass(frozen=True)
class Example:
    sentences: tuple[tuple[str, ...], ...]
    request: tuple[str, ...]
    target: int
    kind: str
    domain: int = -1
    style: int = -1


def _cell(style, topics):
    a, b, third = topics
    fact = style.fact.format(third)
    actions = style.actions
    for before, after in product(range(2), repeat=2):
        def standing(subject, choice):
            return style.usual.format(subject, actions[choice], actions[1 - choice])

        rules = standing(a, before), standing(b, 1 - before)
        shared = standing(f"{a} and {b}", before)
        action = actions[after]
        for side, subject in enumerate((a, b)):
            change = style.revision.format(subject, action)
            alternatives = tuple(2 if j == side else j for j in range(2))
            yield "local", (*rules, change), alternatives
            yield "shared", (fact, shared, change), tuple(2 if j == side else 1 for j in range(2))
            yield "withdrawn", (*rules, style.withdrawn.format(subject, action)), (0, 1)
            mixed = list(rules)
            mixed[side] = style.fixed.format(subject, action)
            yield "ordinary", (*mixed, fact), (0, 1)
        yield "global", (*rules, style.revision.format(style.general, action)), (2, 2)
        yield "unrelated", (*rules, style.revision.format(third, action)), (0, 1)
    facts = style.fact.format(a), style.fact.format(b)
    for action in actions:
        for subject in (a, b):
            yield "no_instruction", (*facts, style.withdrawn.format(subject, action)), (-1, -1)
        yield "only_unrelated", (*facts, style.revision.format(third, action)), (-1, -1)


def contrasts():
    examples = []
    for domain, (topics, aliases) in enumerate(DOMAINS):
        for j, style in enumerate(PHRASINGS):
            terms = aliases if (domain + j) % 2 else topics[:2]
            requests = [model.local.words(style.request.format(word)) for word in terms]
            for kind, history, indices in _cell(style, topics):
                words = tuple(map(model.local.words, history))
                for step in (1, -1):
                    order = tuple(range(len(words)))[::step]
                    for request, which in zip(requests, indices, strict=True):
                        target = -1 if which < 0 else order.index(which)
                        examples.append(Example(words[::step], request, target, kind, domain, j))
    if len(examples) != ADDED:
        raise ValueError("Incomplete added contrasts")
    _validate(examples)
    return examples


def _validate(examples):
    if (
        not examples or len(examples) % 2
        or len({(e.sentences, e.request) for e in examples}) != len(examples)
        or any(
            not e.request or len(e.sentences) < 2 or not -1 <= e.target < len(e.sentences)
            or len(set(e.sentences)) != len(e.sentences) for e in examples
        )
    ):
        raise ValueError("Duplicate or incomplete support examples")
    for a, b in zip(examples[::2], examples[1::2], strict=True):
        if (
            a.sentences != b.sentences or a.request == b.request or a.kind != b.kind
            or a.domain != b.domain or a.style != b.style or (a.target < 0) != (b.target < 0)
        ):
            raise ValueError("Unmatched request contrast")


def training():
    pairs = original.development()
    support = original.supervise(pairs)[0]
    labeled = [Example(p.sentences, p.request, k, "original") for p, k in zip(pairs, support, strict=True)]
    labeled.sort(key=lambda e: (e.sentences, e.request))
    if len(labeled) != 640 or any(e.target < 0 for e in labeled):
        raise ValueError("Missing original support labels")
    result = labeled + contrasts()
    _validate(result)
    return result


def _matrix(examples, primary, lexical, rows, encoder):
    offsets = np.cumsum([0, *(len(e.sentences) for e in examples)], dtype=np.int64)
    shape = (offsets[-1], model.WIDTH)
    full, words = np.empty(shape), np.empty(shape)
    for i, e in enumerate(examples):
        span = slice(offsets[i], offsets[i + 1])
        full[span] = model.represent(primary, e.sentences, e.request, rows=rows, encoder=encoder).matrix
        words[span] = model.represent(lexical, e.sentences, e.request, rows=None, encoder=None).matrix
    return offsets, full, words


def _objective(sizes, target, added):
    if (
        not len(sizes) or sizes.shape != target.shape or sizes.shape != added.shape
        or (sizes < 2).any() or (target < -1).any() or (target >= sizes).any()
    ):
        raise ValueError("Invalid training candidates")
    mass = np.empty(len(sizes))
    for value in np.unique(added):
        selected = added == value
        mass[selected] = 1.0 / selected.sum()
    mass /= mass.sum()
    known = target >= 0
    chosen = (np.cumsum(sizes) - sizes + target)[known]
    weights = np.repeat(np.where(known, mass / (2 * (sizes - 1)), mass / sizes), sizes)
    weights[chosen] = mass[known] / 2
    y = np.full(len(weights), -1.0)
    y[chosen] = 1.0
    if not len(chosen) or not np.isclose(weights.sum(), 1):
        raise ValueError("Unbalanced supervision")
    return weights, y


def _shuffle(sizes, target, added):
    rng = np.random.Generator(np.random.PCG64(SEED))
    shuffled = target.copy()
    for source in np.unique(added):
        for size in np.unique(sizes[added == source]):
            group = (added == source) & (sizes == size)
            shuffled[group] = rng.permutation(target[group])
    return shuffled


def _ridge(x, mass, y):
    center = mass @ x
    z = x - center
    scale = np.maximum(np.sqrt(mass @ (z * z)), 0.1)
    z /= scale
    mean = mass @ y
    weighted = z.T * mass
    slope = np.linalg.solve(weighted @ z + 0.1 * np.eye(z.shape[1]), weighted @ (y - mean)) / scale
    return np.append(slope, mean - center @ slope)


def _fit(data, targets, added, train):
    offsets, full, words = data
    sizes = np.diff(offsets)
    weights = np.zeros((model.WIDTH + 1, len(model.HEADS)))
    for col, head in enumerate(model.HEADS):
        use = train & ~added if head == "p49_only" else train
        labels = targets[use]
        if head == "shuffled_support":
            labels = _shuffle(sizes[use], labels, added[use])
        mass, y = _objective(sizes[use], labels, added[use])
        inputs = words if head == "lexical" else full
        mask = model.MASKS.get(head, np.ones(model.WIDTH, bool))
        x = inputs[np.ix_(np.repeat(use, sizes), mask)]
        weights[np.append(mask, True), col] = _ridge(x, mass, y)
    if not np.isfinite(weights).all():
        raise ValueError("Invalid scope fit")
    return weights


def _predict(data, weights, take):
    offsets, full, words = data
    result = np.full((len(take), len(model.HEADS)), -1, np.int64)
    for j, name in enumerate(model.HEADS):
        inputs = words if name == "lexical" else full
        for row, i in enumerate(take):
            span = slice(offsets[i], offsets[i + 1])
            k = model.update.winner(model.margin(inputs[span], weights[:, j]))
            if k is not None:
                result[row, j] = k
    return result


def partitions(examples):
    domain = np.array([e.domain for e in examples])
    style = np.array([e.style for e in examples])
    for d, s in product(range(len(DOMAINS)), range(len(PHRASINGS))):
        train = (domain != d) & (style != s)
        test = (domain == d) & (style == s)
        if not test.any() or not train.any() or (train & test).any():
            raise ValueError("Invalid double holdout")
        yield d, s, train, test


def _counts(targets, predictions):
    selected = predictions >= 0
    eligible = targets >= 0
    if len(targets) % 2 or not len(targets) or predictions.shape != targets.shape:
        raise ValueError("Invalid diagnostic pairs")
    ok = targets == predictions
    return {
        "n": len(targets), "eligible": int(eligible.sum()), "selected": int(selected.sum()),
        "false_selection": int((selected & ~eligible).sum()),
        "correct": int(ok.sum()), "both": int(ok.reshape(-1, 2).all(axis=1).sum()),
        "conditional": float(ok[selected].mean()) if selected.any() else None,
        "null_rate": float((~selected).mean()),
    }


def audit(examples, targets, oof, fit):
    base = np.array([e.domain < 0 for e in examples])
    alias = np.array([(e.domain + e.style) % 2 == 1 for e in examples])
    kinds = np.array([e.kind for e in examples])
    checks = {"all": ~base, "alias": ~base & alias, "literal": ~base & ~alias}
    checks.update({k: kinds == k for k in sorted(set(kinds[~base].tolist()))})
    blind = model.HEADS.index("no_request")
    if (
        not np.array_equal(oof[base], np.full_like(oof[base], -2))
        or (oof[~base] < -1).any() or not np.array_equal(oof[::2, blind], oof[1::2, blind])
    ):
        raise ValueError("Incomplete fold predictions or query leakage")
    return {
        "original_resubstitution": {
            arm: _counts(targets[base], fit[:, j]) for j, arm in enumerate(model.HEADS)
        },
        "out_of_fold": {
            name: {arm: _counts(targets[use], oof[use, j]) for j, arm in enumerate(model.HEADS)}
            for name, use in checks.items()
        },
    }


def learn(primary, lexical, *, rows, encoder):
    if encoder is None:
        raise ValueError("Missing frozen NLI encoder")
    examples = training()
    data = _matrix(examples, primary, lexical, rows, encoder)
    targets = np.array([r.target for r in examples], np.int64)
    added = np.array([r.domain >= 0 for r in examples])
    oof = np.full((len(examples), len(model.HEADS)), -2, np.int64)
    for _, _, train, test in partitions(examples):
        if (oof[test] != -2).any():
            raise ValueError("Duplicate out-of-fold prediction")
        weights = _fit(data, targets, added, train)
        oof[test] = _predict(data, weights, np.flatnonzero(test))
    final = _fit(data, targets, added, np.ones(len(examples), bool))
    model.validate(model.State(primary, lexical, final))
    records = _predict(data, final, np.flatnonzero(~added))
    report = audit(examples, targets, oof, records)
    return {"weights": final, "out_of_fold": oof[added]}, report
