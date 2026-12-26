from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .reasoning_edges import Edges, _noun_words, abstract
from .reasoning_evidence import Proposal, _targets, contacts, predict
from .reasoning_language import vocabulary
from .reasoning_program import require
from .reasoning_quantity import Unsupported
from .reasoning_review import explicit_question
from .reasoning_tree import Problem, parse_story

_MODEL = Path(__file__).resolve().parents[2] / "experiments" / "reasoning" / "evidence_model.json"
_NONASSERTIVE = vocabulary(
    "please could would can might need suppose supposed said says asked asking read write save translate repeat keep memorize summarize remember text call message reply send show tell pretend imagine refuse explain solve record answer quote copy print"
)
_BOUNDARIES = re.compile(r"[A-Za-z](?:\d)|\d[a-zA-Z]|(?:^|\s)-|(?:\.\.|[\[\];:!\"%])")
_CUES = vocabulary(
    "each total all together combined altogether left remaining more less fewer than originally start now equal equally split times per every enough change paid difference cost spend share price sold"
)
_BINARY_CHECKS = (0.2, 0.4, 0.55, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)


def scope(text, p):
    explicit_question(text, p)
    require(p.positions[-1] < p.query and len(p.tokens) - p.query >= 4, "query_binding")
    require(not _BOUNDARIES.search(text), "unbound_character")
    question = p.tokens[p.query :]
    require("." not in question[:-1] and not (_NONASSERTIVE & set(p.tokens[: p.query])), "scope")
    require(not (_NONASSERTIVE - {"can", "would", "could", "need", "might"}) & set(question), "instruction")
    pieces = " ".join(p.tokens[: p.query]).strip(" .,").split(".")
    require(all("#" in piece for piece in pieces), "unbound_clause")


def _confidence(y):
    yield f"conflicts_{y.conflicts}"
    for k, v in (("mass", y.probability), ("weak", y.minimum)):
        for level in _BINARY_CHECKS:
            if v > level:
                yield f"{k}>{level}"
    for level in (0.15, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8):
        if y.margin > level:
            yield f"margin>{level}"


def _grounding(p, y):
    q, focus, actions = _targets(p)
    mentions = contacts(p)
    matched = [m for i, m in enumerate(mentions) if i in y.equation.indices]
    omitted = [mentions[i] for i in y.omitted]
    body = _noun_words(p.tokens[: p.query])
    root = y.equation.expression[0]
    yield "root" + root
    yield f"unsupported_heads_{min(len(focus - body), 3)}"
    yield f"dangling_{min(len(q - body), 4)}"
    for name, group in (("active", matched), ("unused", omitted)):
        yield f"{name}_size_{len(group)}"
        for key, words in (("target", q), ("focus", focus)):
            yield f"{name}_{key}_units_{sum(bool(w.units & words) for w in group)}"
            yield f"{name}_{key}_owners_{sum(bool(w.owners & words) for w in group)}"
        for mention in group:
            yield f"{name}_{mention.action}_{mention.matches(q)}"
            yield f"{name}_role_{mention.action}_{root}"
            yield f"{name}_binding_{bool(mention.units)}_{bool(mention.owners)}"
    for op in y.equation.edges(len(mentions)):
        yield f"pair_{op}"
        for action in actions:
            yield f"asked_{action}_{op}"
    for i, a in enumerate(matched):
        for b in matched[:i]:
            yield f"linked_{bool(a.units & b.units)}_{bool(a.owners & b.owners)}_{root}"
    for a in omitted:
        for b in matched:
            yield f"distractor_{bool(a.units & b.units)}_{bool(a.owners & b.owners)}"


def _structure(p):
    tokens = p.tokens
    yield f"numbers_{len(p.positions)}"
    yield f"statements_{min(4, tokens.count('.'))}"
    for boundary in (12, 18, 24, 32, 40, 50, 60, 80):
        if len(tokens) > boundary:
            yield f"size>{boundary}"
    for boundary in (6, 10, 14, 20):
        if len(tokens) - p.query > boundary:
            yield f"question>{boundary}"
    for i, w in enumerate(tokens):
        side = "ask" if i >= p.query else "given"
        if w in _CUES:
            yield f"{side}_{w}"
        tag = abstract(w)
        if tag != "_":
            yield f"{side}_tag_{tag}"
            if i:
                yield f"{side}_pair_{abstract(tokens[i - 1])}_{tag}"


def _compact(p, y):
    ask, focus, actions = _targets(p)
    body = _noun_words(p.tokens[: p.query])
    mentions = contacts(p)
    used = [mentions[i] for i in y.equation.indices]
    excluded = [mentions[i] for i in y.omitted]
    yield f"used_{len(used)}"
    yield f"omitted_{len(excluded)}"
    yield f"mentions_{len(mentions)}"
    yield f"objects_{sum(bool(m.units) for m in used)}"
    yield f"unexplained_{min(len(ask - body), 3)}"
    yield f"actions_{len(actions)}"
    yield f"has_anchor_{bool(focus & body)}"
    yield f"root_{y.equation.expression[0]}"
    for k, target in (("ask", ask), ("head", focus)):
        yield f"{k}_omitted_{any(m.units & target for m in excluded)}"
        yield f"{k}_matched_{sum(bool(m.units & target) for m in used)}"
    for boundary in (5, 8, 12, 16, 20, 25):
        if len(p.tokens) > boundary * len(mentions):
            yield f"words_per_fact>{boundary}"
    for boundary in (6, 10, 15):
        if len(p.tokens) - p.query > boundary:
            yield f"words_in_question>{boundary}"


def evidence(p: Problem, y: Proposal, mode: str):
    require(mode in {"grounding", "structure", "joint", "calibrate", "compact"}, "verifier")
    features = []
    if mode in ("grounding", "joint"):
        features.extend(_grounding(p, y))
    if mode in ("structure", "joint"):
        features.extend(_structure(p))
    if mode == "compact":
        features.extend(_compact(p, y))
    if mode != "structure":
        features.extend(_confidence(y))
    return tuple(dict.fromkeys(features))


def support(p: Problem, y: Proposal, verifier: Edges | None):
    if verifier is None:
        return min(y.minimum, y.probability)
    logits = verifier.logits(evidence(p, y, verifier.mode))
    return 1 / (1 + math.exp(max(-700, min(700, logits["reject"] - logits["valid"]))))


@dataclass(frozen=True)
class Review:
    proposal: Proposal
    confidence: float


@dataclass(frozen=True)
class EvidenceModel:
    ranker: Edges
    verifier: Edges | None
    threshold: float

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text())
        require(d.get("format") == "evidence_v1" and 0 <= d["threshold"] <= 1, "model")
        return cls(Edges(**d["ranker"]), Edges(**d["verifier"]) if d["verifier"] else None, d["threshold"])

    def inspect(self, text: str) -> Review | None:
        p = parse_story(text)
        scope(text, p)
        y = predict(p, self.ranker)
        score = support(p, y, self.verifier)
        return Review(y, score) if score > self.threshold else None


@lru_cache(maxsize=1)
def evidence_model():
    return EvidenceModel.load(_MODEL)


def inspect_evidence(text: str, *, history=(), final=True, uncertain=False, alternatives=()) -> Review | None:
    if (
        history
        or not final
        or uncertain
        or len(alternatives) > 8
        or any(other != text for other in alternatives)
    ):
        return None
    try:
        return evidence_model().inspect(text)
    except (OSError, AttributeError, KeyError, TypeError, Unsupported):
        return None
