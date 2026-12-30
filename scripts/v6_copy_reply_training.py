from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from scripts import v6_copy_reply as model


@dataclass(frozen=True, slots=True)
class Label:
    prior: str
    fact: str | None
    topic: str
    selected: tuple[int, ...]
    foils: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class Example:
    label: Label
    targets: tuple[str, str]
    permission: bool | None


def align(words, fact):
    if fact is None:
        return ()
    folded = tuple(w.casefold() for w in words)
    query = tuple(w.casefold() for w in model.tokens((fact,)))
    paths = []
    for first, word in enumerate(folded):
        if word != query[0]:
            continue
        path = [first]
        try:
            for target in query[1:]:
                path.append(folded.index(target, path[-1] + 1))
        except ValueError:
            continue
        paths.append(tuple(path))
    if not paths:
        raise ValueError("Training evidence not in history")
    return min(paths, key=lambda p: (p[-1] - p[0], p))


def _prior(messages):
    if tuple(role for role, _ in messages) != ("system", "user", "assistant", "user"):
        raise ValueError("Unexpected turn structure")
    return messages[1][1]


def _p43(examples):
    first = {}
    for example in examples:
        if example.key.slice != "train":
            raise ValueError("P43 training rows only")
        first.setdefault(example.key.block, (_prior(example.messages), example.key.fact))
    if set(first) != set(range(384)):
        raise ValueError("Missing P43 training blocks")
    labels = []
    for prior, fact in first.values():
        topic = " ".join(w for w in model.tokens((fact,)) if not w.isdecimal())
        labels.append(Label(prior, fact, topic, align(model.tokens((prior,)), fact), ()))
    if len({r.topic for r in labels}) != 32 or len({r.fact for r in labels}) != 384:
        raise ValueError("Changed P43 evidence inventory")
    return tuple(labels)


def _p46(examples, trials):
    if len(examples) != 1024:
        raise ValueError("Changed P46 training count")
    by_prior, groups, ordered = {}, defaultdict(dict), []
    for example, trial in zip(examples, trials, strict=True):
        if example.messages != trial.messages or len(set(example.targets)) != 2:
            raise ValueError("Training reply order changed")
        key = trial.key()
        prior = _prior(example.messages)
        identity = key.block, key.reverse
        row = identity, key.topic, key.fact
        if by_prior.setdefault(prior, row) != row or groups[identity].setdefault(key.state, prior) != prior:
            raise ValueError("Conflicting training evidence")
        ordered.append((prior, example.targets, key.permission))
    if (
        len(by_prior) != 384 or len({row[1] for row in by_prior.values()}) != 64
        or set(groups) != {(i, flip) for i in range(64) for flip in (False, True)}
        or any(len(cells) != 3 for cells in groups.values())
    ):
        raise ValueError("Incomplete P46 training contrasts")
    labels = {}
    for prior, (identity, topic, fact) in by_prior.items():
        words = model.tokens((prior,))
        gold = align(words, fact)
        rivals = []
        for other in groups[identity].values():
            if other == prior:
                continue
            foil = by_prior[other][2]
            path = align(words, foil)
            if path != align(model.tokens((other,)), foil):
                raise ValueError("Alternative evidence moved")
            rivals.append(path)
        if len(set([gold, *rivals])) != 3:
            raise ValueError("Indistinguishable training evidence paths")
        labels[prior] = Label(prior, fact, topic, gold, tuple(rivals))
    return tuple(labels.values()), tuple(Example(labels[prior], targets, action) for prior, targets, action in ordered)


def training():
    from scripts import v6_free_reply_data, v6_grounded_data

    p43 = _p43(v6_grounded_data.train())
    p46, examples = _p46(v6_free_reply_data.train(), v6_free_reply_data._trials(False))
    if len({row.prior for row in p43 + p46}) != len(p43) + len(p46):
        raise ValueError("Repeated training history across sources")
    return p43, p46, examples


def common_words(labels):
    domains = defaultdict(set)
    for label in labels:
        for word in model.tokens((label.prior,)):
            if not any(c.isdigit() for c in word):
                domains[word.casefold()].add(label.topic)
    return frozenset(w for w, topics in domains.items() if len(topics) >= 5)


def demonstrate(label, text):
    words = model.tokens((label.prior,))
    matches = list(model.WORD.finditer(text))
    target = tuple(m.group() for m in matches)
    positions = align(target, label.fact)
    if positions and positions[-1] - positions[0] + 1 != len(positions):
        raise ValueError("Expected contiguous evidence in training target")
    mapping = dict(zip(positions, label.selected, strict=True))
    previous = 0
    result = []
    for i, match in enumerate(matches):
        piece = text[previous:match.end()]
        previous = match.end()
        if i not in mapping:
            if any(ch.isdigit() for ch in piece):
                raise ValueError("Number outside training evidence")
            result.append("=" + piece)
        else:
            origin = words[mapping[i]]
            choice = next(
                (op for op in range(1, len(model.SPECIAL)) if model.copied(op, origin) == piece),
                None,
            )
            if choice is None:
                raise ValueError("Nonliteral training copy")
            result.append(model.SPECIAL[choice])
    if previous != len(text) or not 0 < len(result) < model.CAP:
        raise ValueError("Invalid training utterance")
    return tuple(result) + (model.SPECIAL[model.EOS],)
