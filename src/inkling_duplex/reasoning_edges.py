from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, pairwise

from .reasoning_language import vocabulary
from .reasoning_program import require
from .reasoning_tree import Problem, Selection, select

_GROUPS = {
    "receive": "gain gains gained get gets got earn earns earned found find buys buy bought receive receives received collect collected wins win won put",
    "send": "lose lost loses give gave gives donate donates donated sold sell sells remove removed took eat ate eats used use spent spend spends paid leave",
    "own": "have has had own owns owned hold holds contains contain holding",
    "sum": "combined together altogether total sum totals totalled totaled overall",
    "remain": "left leftover remains remaining rest remain change still now currently",
    "delta": "longer shorter taller higher fewer farther older younger larger smaller more less than difference heavier lighter",
    "scale": "times twice double triple product rows columns",
    "each": "per each every apiece",
    "share": "share divide divides shared divided split separate equally evenly",
    "initial": "originally before initially beginning first start started begins",
    "ask": "what what's who whom which where when whose how",
    "count": "many much far big high often wide tall old",
    "money": "$ cent cents coin coins penny pennies dollars dollar bucks money cost costs price value",
    "time": "year years day days week weeks hours hour minute minutes month months seconds",
    "weight": "gram grams pounds pound kilograms kg tons ounces",
    "length": "long feet foot inches miles mile meters yards yard centimeters",
    "pronoun": "i we my our you your he him his she her hers they them their us",
    "state": "are were was is be been being did does do could would can will should must",
}
_KINDS = {token: tag for tag, terms in _GROUPS.items() for token in terms.split()}
_GLUE = vocabulary(
    "a an the that for by if in to up at and with of as or on from into out but then after all . , ? #"
)
_BLOCK = _GLUE | vocabulary(
    "it its this these those there new some any different last yesterday today next further another extra very so"
)
_TRANSITIONS = vocabulary("receive send own state sum remain delta scale each share initial")
_SKIP = _TRANSITIONS | {"pronoun", "ask", "count"}


def abstract(word: str) -> str:
    return _KINDS.get(word, word if word in _GLUE else "_")


def _head(word: str) -> str:
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _noun_words(words):
    return {_head(w) for w in words if w not in _BLOCK and abstract(w) not in _SKIP}


def _terms(prefix: str, words, *, bigrams=True):
    yield from (prefix + w for w in words if w != "_")
    if bigrams:
        yield from (prefix + a + "_" + b for a, b in pairwise(words) if (a, b) != ("_", "_"))


def _mention(p: Problem, i: int):
    loc = p.positions[i]
    start = p.positions[i - 1] + 1 if i else 0
    end = p.positions[i + 1] if i + 1 < len(p.positions) else len(p.tokens)
    prior = p.tokens[start:loc]
    following = p.tokens[loc + 1 : end]
    before = prior[len(prior) - prior[::-1].index(".") :] if "." in prior else prior
    after = following[: following.index(".")] if "." in following else following
    action = next((tag for w in reversed(before) if (tag := abstract(w)) in _TRANSITIONS - {"state"}), "_")
    unit = []
    if before[-1:] == ("$",):
        unit.append("dollar")
    for w in after[:3]:
        if w in _GLUE or abstract(w) in _TRANSITIONS:
            break
        unit.append(w)
    return before[-6:], after[:6], action, _noun_words(unit)


def pair_features(p: Problem, mode: str) -> list[tuple[str, ...]]:
    require(mode in {"bag", "blind", "edges", "abstract"}, "edge_mode")
    if mode == "blind":
        p = p.remove_query()
    pairs = list(combinations(range(len(p.positions)), 2))
    if mode == "bag":
        return [tuple(dict.fromkeys(_terms("w", p.tokens, bigrams=False)))] * len(pairs)
    mentions = [_mention(p, i) for i in range(len(p.positions))]
    question = p.tokens[p.query :]
    requested = _noun_words(question[:6])
    shape = tuple(abstract(w) for w in p.tokens)
    base = ["size" + str(len(p.positions))]
    base.extend(_terms("s", shape, bigrams=False))
    base.extend(_terms("qS", shape[p.query :]))
    if mode != "abstract":
        base.extend(_terms("w", p.tokens, bigrams=False))
        base.extend(_terms("qW", question))
    result = []
    for i, j in pairs:
        lo, hi = p.positions[i], p.positions[j]
        gap = p.tokens[lo + 1 : hi]
        features = [
            *base,
            f"ij{i}_{j}",
            f"first{i == 0}",
            f"final{j == len(p.positions) - 1}",
            f"sentence{'.' not in gap}",
            f"adjacent{j == i + 1}",
            f"verb{mentions[i][2]}_{mentions[j][2]}",
            f"units{bool(mentions[i][3] & mentions[j][3])}",
            f"query_units{bool(mentions[i][3] & requested)}_{bool(mentions[j][3] & requested)}",
        ]
        features.extend(_terms("gapS", shape[lo + 1 : hi]))
        if mode != "abstract":
            features.extend(_terms("gapW", gap))
        for k, prefix in ((i, "a"), (j, "b")):
            before, after, action, unit = mentions[k]
            features.extend(
                [
                    prefix + "act" + action,
                    prefix + "query" + str(p.positions[k] >= p.query),
                    prefix + "unit" + str(bool(unit)),
                    prefix + "match" + str(bool(unit & requested)),
                    prefix + "owner" + str(bool(_noun_words(before) & _noun_words(question))),
                    prefix + "price" + str(before[-1:] == ("$",)),
                ]
            )
            for side, words in (("L", before), ("R", after)):
                tags = tuple(abstract(w) for w in words)
                features.extend(_terms(prefix + side + "s", tags))
                if mode != "abstract":
                    features.extend(_terms(prefix + side + "w", words))
        result.append(tuple(dict.fromkeys(features)))
    return result


@dataclass(frozen=True)
class Edges:
    mode: str
    labels: tuple[str, ...]
    bias: list[int]
    weights: dict[str, list[int]]
    scale: int

    def logits(self, features) -> dict[str, float]:
        scores = self.bias.copy()
        for feature in features:
            if weights := self.weights.get(feature):
                for i, value in enumerate(weights):
                    scores[i] += value
        return {k: v / self.scale for k, v in zip(self.labels, scores, strict=True)}

    def scores(self, p: Problem) -> list[dict[str, float]]:
        return [self.logits(features) for features in pair_features(p, self.mode)]

    def predict(self, p: Problem) -> Selection:
        return select(p, self.scores(p))


def combine(p: Problem, first: Edges, second: Edges, weight: float) -> Selection:
    require(0 <= weight <= 1 and first.labels == second.labels, "ensemble")
    scores = [
        {k: a[k] * (1 - weight) + b[k] * weight for k in first.labels}
        for a, b in zip(first.scores(p), second.scores(p), strict=True)
    ]
    return select(p, scores)
