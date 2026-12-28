from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Example:
    first: tuple[str, ...]
    second: tuple[str, ...]
    stress: int
    cue: tuple[float, ...]
    label: int


SETS = {
    "train": (
        384,
        33991,
        "alma edgar noor theo heidi nico sanjay nina pia kofi esme louie erin otto iris clive remy daria",
        "posters spoons gloves blankets curtains magnets bookmarks cushions notebooks socks diaries stickers scarves puzzles lanterns envelopes stamps rulers postcards",
        (
            ("sent", "send"),
            ("mailed", "mail"),
            ("offered", "offer"),
            ("lent", "lend"),
            ("sold", "sell"),
            ("brought", "bring"),
            ("handed", "hand"),
            ("showed", "show"),
        ),
    ),
    "dev": (
        48,
        33993,
        "hugo cora leon nadia felix vida lars zara",
        "shells badges pens pillows maps lamps cables records",
        (("tossed", "toss"), ("passed", "pass"), ("bought", "buy")),
    ),
}


@lru_cache(maxsize=2)
def possibilities(stress):
    if stress not in (3, 4):
        raise ValueError("Unregistered contrast location")
    events = tuple(product(range(2), repeat=2))
    forbidden = (1, 0) if stress == 3 else (0, 1)
    viable = []
    for flags in product((False, True), repeat=4):
        world = frozenset(e for e, present in zip(events, flags, strict=True) if present)
        if (0, 0) in world and forbidden not in world:
            viable.append(world)
    return tuple(viable)


def implication(stress, hypothesis, negate):
    values = [(hypothesis in world) != bool(negate) for world in possibilities(stress)]
    if all(values):
        return 0
    return 1 if any(values) else 2


def salience(rng, position):
    x = rng.normal(0, 0.45, 5)
    x[position] += rng.uniform(1.5, 5.0)
    x -= x.mean()
    x *= min(1.0, 6.0 / np.abs(x).max())
    return tuple(float(v) for v in x)


def examples(part):
    if part not in SETS:
        raise ValueError("Only synthetic train and development scenarios are supported")
    count, seed, people, objects, verbs = SETS[part]
    names, things = people.split(), objects.split()
    rng = np.random.default_rng(seed)
    stems = [row for row in product(names, verbs, names, things) if row[0] != row[2]]
    groups = []
    for idx in rng.choice(len(stems), count, replace=False):
        subject, (past, base), listener, item = stems[idx]
        person = listener, str(rng.choice([v for v in names if v not in (subject, listener)]))
        obj = item, str(rng.choice([v for v in things if v != item]))
        premise = (subject, "only", past, listener, item)
        cues = {i: salience(rng, i) for i in (3, 4)}
        queries = []
        for pair, neg in product(((1, 0), (0, 1), (0, 0)), (False, True)):
            head = ("didn't", base) if neg else (("also", past) if any(pair) else (past,))
            hypothesis = (subject, *head, person[pair[0]], obj[pair[1]])
            for i, cue in cues.items():
                queries.append(Example(premise, hypothesis, i, cue, implication(i, pair, neg)))
        groups.append(tuple(queries))
    return groups


def render(keys, vocab, cfg):
    left, slot, right = cfg["audio_start_pad_end"]
    pad = cfg["pad"]

    @lru_cache(maxsize=4096)
    def encode(text):
        ids = vocab.encode(text, add_special_tokens=False)
        if (
            not ids
            or vocab.decode(ids, skip_special_tokens=False) != text
            or set(ids) & {left, slot, right, pad}
            or min(ids) < 0
        ):
            raise ValueError("Unrepresentable content or special token in text")
        return tuple(ids)

    rows = []
    for first, second in keys:
        if len(first) != 5 or not 4 <= len(second) <= 6:
            raise ValueError("Unexpected number of words")
        ids = list(encode(cfg["prefix"]))
        for word in first:
            ids.extend(encode(" " + word))
            ids.extend((left, slot, right))
        ids.extend(encode(cfg["separate"]))
        ids.extend(encode(" " + " ".join(second)))
        ids.extend(encode(cfg["finish"]))
        rows.append(ids)
    if not rows or max(map(len, rows)) > cfg["maximum"]:
        raise ValueError("Unregistered token length")
    ids = np.full((len(rows), max(map(len, rows))), pad, np.int32)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = row
    return ids


def pack(groups, vocab, cfg):
    for group in groups:
        if (
            len(group) != 12
            or Counter(x.label for x in group) != {0: 4, 1: 4, 2: 4}
            or len({q.first for q in group}) != 1
            or len({q.second for q in group}) != 6
            or any(
                (a.stress, b.stress) != (3, 4) or a.second != b.second
                for a, b in zip(group[::2], group[1::2], strict=True)
            )
            or any(len({q.cue for q in group if q.stress == p}) != 1 for p in (3, 4))
        ):
            raise ValueError("Unmatched or incomplete synthetic group")
    ids = render(((x.first, x.second) for g in groups for x in g), vocab, cfg)
    shape = (len(groups), 12)
    return {
        "ids": ids.reshape(*shape, -1),
        "cues": np.asarray([[q.cue for q in g] for g in groups], dtype=np.float32),
        "labels": np.asarray([[q.label for q in g] for g in groups], dtype=np.int64),
    }
