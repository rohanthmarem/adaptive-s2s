from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from pathlib import Path

from .reasoning_clock import Clock
from .reasoning_language import Sentence, vocabulary
from .reasoning_program import require
from .reasoning_timeline import ACTIVITIES

_KINDS = vocabulary("box case tray carton pack crate bundle bag shelf set row table basket bin")
_TERMS = {
    "activity": ACTIVITIES
    | vocabulary(
        "business service cafe shop library store project market stretch cleaning studying reading shopping"
    ),
    "begin": vocabulary(
        "begin begins beginning start starts starting started began depart departs opens opening"
    ),
    "finish": vocabulary(
        "finish finishes finished end ends ending ended stop closes closing done complete completed wraps"
    ),
    "timed": vocabulary("takes take lasts last lasting runs requires taking needs"),
    "pay": vocabulary("afford pay cover costs cost price priced subtotal budget charging charges"),
    "spend": vocabulary(
        "spend spent paid gave give lost lose used use remove take donate donated sell sold selling subtract minus"
    ),
    "add": vocabulary(
        "gain gained get got collect collected bought buy buys found find earn earned received receive adding add combine combined plus together sum"
    ),
    "full": vocabulary("enough fit fits room hold holds holding accommodate supply suffice sufficient"),
    "rate": vocabulary("each apiece per every"),
    "divide": vocabulary("divide divided evenly equally split shared equal"),
}
_CLUSTERS = {w: group for group, terms in _TERMS.items() for w in terms}


def atom(q):
    if isinstance(q, Clock):
        return "CLOCK"
    if q.unit.domain == "count" and q.unit.singular in _KINDS:
        return "BUNDLE"
    return q.unit.domain.upper()


def family(s: Sentence):
    if any(isinstance(q, Clock) for q in s.facts):
        return "time"
    if "how" in s.tokens or "what" in s.tokens or "what's" in s.tokens:
        return "open"
    return "comparison"


def role_features(s: Sentence) -> list[tuple[str, ...]]:
    atoms = tuple(atom(q) for q in s.facts)
    tokens = tuple(atoms[t] if isinstance(t, int) else t for t in s.tokens)
    positions = [i for i, t in enumerate(s.tokens) if isinstance(t, int)]
    lexical = tuple(_CLUSTERS.get(w, w) for w in tokens)
    cut = tokens.index("@") if "@" in tokens else len(tokens)
    kind = family(s)
    signature = ".".join(atoms)
    frame = ".".join(sorted(set(atoms)))
    features = []
    for i, pos in enumerate(positions):
        unit = atoms[i]
        region = "query" if pos > cut else "context"
        prev = positions[i - 1] + 1 if i else 0
        next_pos = positions[i + 1] if i + 1 < len(atoms) else len(tokens)
        parts = [
            "unit=" + unit,
            "frame=" + frame,
            "family=" + kind,
            "position=" + str(i),
            "unit_position=" + unit + str(atoms[:i].count(unit)),
            "signature=" + signature + "." + str(i),
            "side=" + region,
            "side_unit=" + region + unit,
            "last=" + str(i == len(atoms) - 1),
            "frequency=" + str(atoms.count(unit)),
        ]
        for stream, level in ((tokens, "w"), (lexical, "c")):
            before = stream[max(prev, pos - 5) : pos]
            after = stream[pos + 1 : min(next_pos, pos + 5)]
            parts.extend(level + "L" + w for w in before)
            parts.extend(level + "R" + w for w in after)
            if before:
                parts.extend((level + "l=" + before[-1], level + "l2=" + " ".join(before[-2:])))
            if after:
                parts.extend((level + "r=" + after[0], level + "r2=" + " ".join(after[:2])))
        features.append(tuple(dict.fromkeys(parts)))
    return features


@dataclass(frozen=True)
class Model:
    labels: tuple[str, ...]
    weights: dict[str, list[int]]
    bias: tuple[int, ...]
    scale: int
    threshold: dict[str, float]
    words: frozenset[str]

    @classmethod
    def load(cls, path: Path):
        return cls.from_data(json.loads(path.read_text()))

    @classmethod
    def from_data(cls, data):
        require(isinstance(data, dict) and data.get("format") == "role_linear_v1", "model_format")
        require(isinstance(data["weights"], dict) and isinstance(data["threshold"], dict), "model_arrays")
        labels = tuple(data["labels"])
        require(
            set(labels)
            == vocabulary(
                "reject start end duration base increase decrease target lots rate percent divisor"
            ),
            "labels",
        )
        require(len(set(labels)) == len(labels) == len(data["bias"]), "label_count")
        require(
            all(len(v) == len(labels) and all(type(w) is int for w in v) for v in data["weights"].values()),
            "weights",
        )
        require(all(type(w) is int for w in data["bias"]), "bias")
        require(
            type(data["scale"]) is int
            and data["scale"] > 0
            and all(0 <= x <= 1 for x in data["threshold"].values()),
            "scale",
        )
        return cls(
            labels,
            data["weights"],
            tuple(data["bias"]),
            data["scale"],
            data["threshold"],
            frozenset(data["words"]),
        )

    def logits(self, features: tuple[str, ...]) -> dict[str, float]:
        scores = list(self.bias)
        for feature in features:
            weights = self.weights.get(feature)
            if weights is not None:
                for i, value in enumerate(weights):
                    scores[i] += value
        high = max(scores)
        return {k: (n - high) / self.scale for k, n in zip(self.labels, scores, strict=True)}


@dataclass(frozen=True)
class Assignment:
    roles: tuple[str, ...]
    confidence: float
    margin: float
    rejected: bool


@lru_cache(maxsize=96)
def _candidates(atoms: tuple[str, ...], question: str):
    if question == "time":
        if atoms.count("CLOCK") != 2 or set(atoms) != {"CLOCK", "DURATION"}:
            return ()
        return tuple(
            tuple(
                "duration" if a == "DURATION" else "start" if i == origin else "end"
                for i, a in enumerate(atoms)
            )
            for origin, a in enumerate(atoms)
            if a == "CLOCK"
        )
    slots = () if question == "open" else ("target",)
    count = len(atoms) - len(slots)
    shapes = {
        1: [("base",)],
        2: [
            ("base", "increase"),
            ("base", "decrease"),
            ("lots", "rate"),
            ("base", "divisor"),
            ("percent", "base"),
        ],
        3: [
            ("base", "increase", "decrease"),
            ("base", "decrease", "decrease"),
            ("base", "increase", "increase"),
            ("base", "lots", "rate"),
        ],
    }.get(count, [])
    choices = []
    for shape in shapes:
        for role in sorted(set(permutations((*shape, *slots)))):
            if any(
                r in ("divisor", "percent")
                and a != "ARITHMETIC"
                or r == "lots"
                and a not in ("BUNDLE", "COUNT", "ARITHMETIC")
                for r, a in zip(role, atoms, strict=True)
            ):
                continue
            choices.append(role)
    return tuple(choices)


def assign(s: Sentence, model: Model) -> Assignment:
    require(2 <= len(s.facts) <= 4, "role_arity")
    candidates = _candidates(tuple(atom(q) for q in s.facts), family(s))
    require(candidates, "no_role_shape")
    scores = [model.logits(features) for features in role_features(s)]
    ranks = sorted(
        (
            (sum(row[r] for r, row in zip(candidate, scores, strict=True)), candidate)
            for candidate in candidates
        ),
        reverse=True,
    )
    best, roles = ranks[0]
    margin = best - ranks[1][0] if len(ranks) > 1 else math.inf
    unaries = [
        math.exp(row[r]) / sum(math.exp(value) for value in row.values())
        for r, row in zip(roles, scores, strict=True)
    ]
    confidence = min(min(unaries), 1 - math.exp(-margin))
    return Assignment(roles, confidence, margin, any(row["reject"] == 0 for row in scores))
