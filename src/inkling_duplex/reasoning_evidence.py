from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

from .reasoning_edges import Edges, _mention, _noun_words, abstract, pair_features
from .reasoning_factors import factor_features
from .reasoning_program import require
from .reasoning_tree import Problem, Tree, candidates, execute, label_pairs


@dataclass(frozen=True)
class Equation:
    indices: tuple[int, ...]
    expression: Tree

    def unused(self, n):
        require(
            len(self.indices) >= 2
            and tuple(sorted(set(self.indices))) == self.indices
            and self.indices[0] >= 0
            and self.indices[-1] < n,
            "source_indices",
        )
        return tuple(i for i in range(n) if i not in self.indices)

    def evaluate(self, values):
        self.unused(len(values))
        return execute(self.expression, tuple(values[i] for i in self.indices))

    def edges(self, n):
        unused = self.unused(n)
        ops = iter(label_pairs(self.expression, len(self.indices)))
        return tuple(
            "neither"
            if i in unused and j in unused
            else "only_right"
            if i in unused
            else "only_left"
            if j in unused
            else next(ops)
            for i, j in combinations(range(n), 2)
        )


@lru_cache(maxsize=3)
def inventory(n):
    require(2 <= n <= 4, "arity")
    records = []
    for k in range(n, 1, -1):
        for used in combinations(range(n), k):
            for expr, _ in candidates(k):
                eq = Equation(used, expr)
                records.append((eq, eq.edges(n)))
    require(len({edges for _, edges in records}) == len(records), "ambiguous_program")
    return tuple(records)


@dataclass(frozen=True)
class Proposal:
    equation: Equation
    value: Fraction
    omitted: tuple[int, ...]
    margin: float
    probability: float
    minimum: float
    conflicts: int


def rank(p: Problem, scores, *, complete=False):
    n = len(p.positions)
    require(len(scores) == n * (n - 1) // 2, "edge_count")
    options = inventory(n)
    if complete:
        options = options[: len(candidates(n))]
    totals = [sum(row[label] for row, label in zip(scores, code, strict=True)) for _, code in options]
    best = max(range(len(totals)), key=totals.__getitem__)
    eq, edges = options[best]
    top = totals[best]
    margin = top - max(x for i, x in enumerate(totals) if i != best)
    probability = 1 / sum(math.exp(x - top) for x in totals)
    weakest = 1.0
    conflicts = 0
    for row, label in zip(scores, edges, strict=True):
        peak = max(row.values())
        if row[label] < peak:
            conflicts += 1
        weakest = min(weakest, math.exp(row[label] - peak) / sum(math.exp(x - peak) for x in row.values()))
    return Proposal(eq, eq.evaluate(p.values), eq.unused(n), margin, probability, weakest, conflicts)


@dataclass(frozen=True)
class Contact:
    owners: frozenset[str]
    units: frozenset[str]
    action: str
    context: frozenset[str]

    def matches(self, q):
        return f"{int(bool(self.owners & q))}{int(bool(self.units & q))}{int(bool(self.context & q))}"


def contacts(p):
    result = []
    for i in range(len(p.positions)):
        before, after, action, units = _mention(p, i)
        owners = _noun_words(before)
        context = _noun_words(after) - units
        result.append(Contact(frozenset(owners), frozenset(units), action, frozenset(context)))
    return result


def _targets(p):
    ask = p.tokens[p.query :]
    return (
        _noun_words(ask),
        _noun_words(ask[2:5]),
        tuple(
            sorted(
                {abstract(w) for w in ask}
                & {"remain", "delta", "own", "send", "receive", "sum", "initial", "scale", "share", "each"}
            )
        ),
    )


def _identity(a, b):
    return "both" if a and b else "left" if a else "right" if b else "none"


def relations(p: Problem):
    features = factor_features(p)
    q, focus, actions = _targets(p)
    points = contacts(p)
    links = [x.matches(q) for x in points]
    partial = [x.matches(focus) for x in points]
    active = [sum(k in x.units for x in points) for k in focus]
    for edge, (i, j) in enumerate(combinations(range(len(points)), 2)):
        a, b = points[i], points[j]
        new = [
            f"anchors_{links[i]}_{links[j]}",
            f"heads_{partial[i]}_{partial[j]}",
            f"common_{bool(a.units & b.units)}_{bool(a.owners & b.owners)}",
            f"exchange_{bool(a.owners & b.context)}_{bool(a.context & b.owners)}",
            f"topic_{max(active, default=0)}",
            f"query_action_{a.action in actions}_{b.action in actions}",
        ]
        for key, point, other in (("l", a, b), ("r", b, a)):
            share = sum(bool(x.units & point.units) for x in points)
            connected = sum(bool(x.owners & point.owners) for x in points)
            new.extend(
                [
                    f"{key}_link_degree_{share}_{connected}",
                    f"{key}_bridge_{bool(point.units & other.context)}_{bool(other.units & point.owners)}",
                    f"{key}_role_{point.action}_{point.matches(q)}",
                    f"{key}_asked_{share}_{bool(point.units & focus)}",
                ]
            )
        for action in actions:
            new.extend(
                [
                    f"focus_{action}_{_identity(a.units & focus, b.units & focus)}",
                    f"identity_{action}_{_identity(a.owners & q, b.owners & q)}",
                    f"relation_{action}_{_identity(a.context & q, b.context & q)}",
                ]
            )
        features[edge] += tuple(new)
    return features


def vectors(p: Problem, mode: str):
    if mode == "relations":
        return relations(p)
    if mode == "factors":
        return factor_features(p)
    return pair_features(p, mode)


def predict(p: Problem, model: Edges, *, complete=False):
    return rank(p, [model.logits(v) for v in vectors(p, model.mode)], complete=complete)
