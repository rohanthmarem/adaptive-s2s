from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .reasoning_edges import (
    Edges,
    _head,
    _mention,
    _noun_words,
    abstract,
    pair_features,
)
from .reasoning_language import vocabulary
from .reasoning_tree import Problem, Selection, select

FACTORS = {
    "+": ("sum", "query"),
    "-": ("sum", "left"),
    "r-": ("sum", "right"),
    "*": ("product", "query"),
    "/": ("product", "left"),
    "r/": ("product", "right"),
}
_RATE = vocabulary("each per apiece every equally share shares")
_MORE = vocabulary("more older taller larger higher greater longer further farther heavier")
_LESS = vocabulary("less fewer younger shorter smaller lower lighter")
_TARGETS = vocabulary(
    "left remain remaining altogether total combined together more fewer less additional still change difference initially now originally"
)
_BIND = vocabulary(
    "total altogether all combined originally had has have now left each per every after before more fewer less times evenly equally"
)
_ROLES = vocabulary("receive send own remain share scale initial delta sum each")


def _overlap(a, b):
    common = a & b
    if not common:
        return "none"
    return "exact" if a == b else "partial"


def _locations(words, search):
    return tuple(i for i, w in enumerate(words) if w in search)


def _orientation(q, owner_a, owner_b):
    if "than" not in q:
        return ""
    cut = q.index("than")
    a, b = _noun_words(q[:cut]), _noun_words(q[cut + 1 :])
    if owner_a & a and owner_b & b and not (owner_a & b or owner_b & a):
        return "a"
    if owner_b & a and owner_a & b and not (owner_a & a or owner_b & b):
        return "b"
    return ""


def factor_features(p: Problem):
    base = pair_features(p, "abstract")
    asks = p.tokens[p.query :]
    requested = _noun_words(asks[:6])
    cues = set(asks) & _TARGETS
    if "in" in asks and "all" in asks:
        cues.add("in_all")
    if "than" in asks:
        cues.add("compared")
    rates = _locations(p.tokens, _RATE)
    mentions = [_mention(p, i) for i in range(len(p.values))]
    tags = tuple(abstract(w) for w in p.tokens)
    result = []
    for features, (i, j) in zip(base, combinations(range(len(p.values)), 2), strict=True):
        items = list(features)
        a, b = mentions[i], mentions[j]
        identities = _orientation(asks, _noun_words(a[0]), _noun_words(b[0]))
        if identities:
            for polar, markers in (("more", _MORE), ("less", _LESS)):
                if markers & set(asks):
                    items.append("compare_" + identities + "_" + polar)
        unit = _overlap(a[3], b[3])
        hits = (_overlap(a[3], requested), _overlap(b[3], requested))
        items.append("same_unit_" + unit)
        items.append("q_relation_" + "_".join(hits))
        items.extend("qcue_" + t for t in sorted(cues))
        items.extend("qword_" + t for t in asks if t in _BIND)
        items.append("rate_in_query_" + str(any(r >= p.query for r in rates)))
        for k, key in ((i, "a"), (j, "b")):
            before, after, action, units = mentions[k]
            loc = p.positions[k]
            nearest = min(rates, key=lambda j: abs(j - loc)) if rates else None
            relative = "none" if nearest is None else "before" if nearest < loc else "after"
            near = relative if nearest is not None and abs(loc - nearest) <= 4 else "far"
            items.append(key + "near_rate_" + near)
            items.append(key + "near_unit_" + near + "_" + _overlap(units, requested))
            items.append(key + "rate_same_" + near + "_" + unit)
            for w in _BIND.intersection(before[-4:]):
                items.append(key + "before_" + w)
            for w in _BIND.intersection(after[:4]):
                items.append(key + "after_" + w)
            for cue in cues:
                items.append(key + "cue_action_" + cue + "_" + action)
                items.append(key + "cue_unit_" + cue + "_" + unit)
            for index in (loc - 1, loc + 1):
                if 0 <= index < len(tags):
                    items.append(key + str(index - loc) + tags[index])
            if "than" in after:
                items.append(key + "delta")
            for noun in units:
                if any(_head(w) == noun and idx and asks[idx - 1] in _RATE for idx, w in enumerate(asks)):
                    items.append(key + "asked_rate")
        for t in _ROLES.intersection(tags[p.query :]):
            items.append("qstructure_" + t + "_" + a[2] + "_" + b[2])
        result.append(tuple(dict.fromkeys(items)))
    return result


@dataclass(frozen=True)
class Factored:
    operation: Edges
    whole: Edges
    direct: Edges

    def scores(self, p: Problem, weight: float):
        scores = []
        for vector in factor_features(p):
            op = self.operation.logits(vector)
            root = self.whole.logits(vector)
            direct = self.direct.logits(vector)
            scores.append(
                {
                    label: (1 - weight) * direct[label] + weight * (op[x] + root[y])
                    for label, (x, y) in FACTORS.items()
                }
            )
        return scores

    def predict(self, p: Problem, weight: float) -> Selection:
        return select(p, self.scores(p, weight))
