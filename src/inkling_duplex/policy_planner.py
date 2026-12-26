from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .policy import ReplyPlan, ReplyTurn, final_cue
from .policy_acoustics import FinalSpan

_WORDS = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")
_PREAMBLE = re.compile(
    r"^(?:(?:sorry|excuse me|well|oh|uh|um|actually|but|"
    r"i (?:don['’]?t|do not) know|i(?:['’]?m| am) not sure)[,.;:!-]* )+",
    re.IGNORECASE,
)
_RESERVED = re.compile(r"\b(?:quote|verbatim|word for word|exact words|no thanks|no thank you|not ready)\b")
_WORD_CLASSES = {
    "filler": frozenset(["um", "er", "uh", "erm", "ah", "oh", "hmm"]),
    "question": frozenset(["how", "what", "where", "why", "which", "when", "who"]),
    "contrast": frozenset(
        ["but", "however", "otherwise", "except", "rather", "if", "though", "whereas", "unless", "although"]
    ),
    "negative": frozenset(["no", "not", "never", "neither", "none", "nobody", "nothing"]),
    "modal": frozenset(
        ["maybe", "possibly", "probably", "depends", "could", "would", "might", "may", "should"]
    ),
    "hedge": frozenset(
        ["think", "guess", "suppose", "sure", "certain", "reckon", "dunno", "know", "imagine"]
    ),
}
_CUE_VALUES = {
    "terminal": ("rise", "flat", "fall"),
    "rate": ("slower", "stable", "faster"),
    "length": ("short", "usual", "long"),
    "energy": ("quiet", "usual", "loud"),
}


def tokens(text: str) -> list[str]:
    return _WORDS.findall(text.casefold().replace("’", "'"))


def text_features(text: str) -> dict[str, float]:
    words = tokens(text)
    if not words:
        return {}
    unique = set(words)
    features = {
        "size": math.log1p(len(words)),
        "repeat": float(len(unique) != len(words)),
        "first:" + words[0]: 1.0,
        "last:" + words[-1]: 1.0,
    }
    features.update({"word:" + w: 1.0 for w in unique})
    features.update({f"pair:{a} {b}": 1.0 for a, b in itertools.pairwise(words)})
    features.update({k: 1.0 for k, forms in _WORD_CLASSES.items() if not unique.isdisjoint(forms)})
    if any(w.endswith("n't") for w in words):
        features["negative"] = 1.0
    return features


def voice_features(text: str, cue_suffix: str, span: FinalSpan | None = None) -> dict[str, float]:
    if span is not None and span.evidence != "good":
        return {}
    tags = final_cue(text, cue_suffix)
    tags.setdefault("energy", "usual")
    if not all(tags.get(k) in values for k, values in _CUE_VALUES.items()):
        return {}
    return {f"{k}:{tags[k]}": 1.0 for k in _CUE_VALUES}


def planner_guard(turn: ReplyTurn, history: Sequence[str]) -> ReplyPlan | None:
    if protected := turn.protected(history):
        return protected
    remainder = _PREAMBLE.sub("", turn.clean)
    if remainder != turn.clean and (request := ReplyTurn.parse(remainder).protected(history)):
        if request.action == "confirm":
            return turn.plan("plain")
        return turn.plan(request.action, request.direct_reply)
    if "?" in turn.clean or _RESERVED.search(turn.words):
        return turn.plan("plain")
    for fragment in re.split(r"[,;.!]|\b(?:but|however)\b", remainder, flags=re.IGNORECASE):
        words = re.sub(r"^(?:maybe|perhaps) ", "", ReplyTurn.parse(fragment).words)
        if words and words != turn.words and ReplyTurn(words, words).protected(history):
            return turn.plan("plain")
    return None


@dataclass(frozen=True)
class LinearScore:
    bias: float
    weights: Mapping[str, float]

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.bias, *self.weights.values())):
            raise ValueError("Non-finite planner weight")

    def __call__(self, features: Mapping[str, float]) -> float:
        return self.bias + math.fsum(self.weights.get(k, 0.0) * v for k, v in features.items())


@dataclass(frozen=True)
class ReplyPlanner:
    text: LinearScore
    voice: LinearScore
    threshold: float
    strength: float

    def __post_init__(self):
        if not math.isfinite(self.threshold) or not 0 <= self.strength <= 1:
            raise ValueError("Invalid planner operating point")

    @classmethod
    def from_file(cls, path: Path | str) -> ReplyPlanner:
        data = json.loads(Path(path).read_text())
        return cls(
            text=LinearScore(**data["text"]),
            voice=LinearScore(**data["voice"]),
            threshold=data["threshold"],
            strength=data["strength"],
        )

    def score(self, text: str, cue_suffix: str = "", *, span: FinalSpan | None = None) -> float:
        score = self.text(text_features(text))
        voice = voice_features(text, cue_suffix, span)
        if voice:
            score += self.strength * self.voice(voice)
        return score

    def plan(
        self,
        text: str,
        cue_suffix: str = "",
        *,
        history: Sequence[str] = (),
        span: FinalSpan | None = None,
        mode: str = "fused",
    ) -> ReplyPlan:
        if mode not in ("fused", "text", "none"):
            raise ValueError(f"Unknown planner mode {mode}")
        turn = ReplyTurn.parse(text)
        if protected := planner_guard(turn, history):
            return protected
        if mode == "none":
            return turn.plan("plain")
        score = self.score(text, cue_suffix if mode == "fused" else "", span=span)
        return turn.plan("tentative" if score >= self.threshold else "plain")
