from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .reasoning_edges import Edges
from .reasoning_factors import Factored
from .reasoning_language import vocabulary
from .reasoning_program import require
from .reasoning_tree import Problem, Selection, parse_story

_PATH = Path(__file__).resolve().parents[2] / "experiments" / "reasoning" / "tree_model.json"
_UNRESOLVED = vocabulary(
    "actually wait sorry instead wrong guess around roughly approximately about maybe correction "
    "meant rather forget ignore cancel estimate discount percent tax postage remainder fee "
    "clock timezones speed nearest rounded round "
    "probably usually sometimes iffy except almost unless never not translate write quote repeat "
    "schedule should safe advise advice triple twice double half quarter "
    "ratios probability rectangle length width perimeter square triangle area cube gcd lcm"
)
_UNPARSED = re.compile(r"\d[/:]\d|(?:^|\s)-\d|[$€£¥]\s*[-+]|[^\w\s,.?'$!-]|n't\b", re.IGNORECASE)
_WH = vocabulary("how what what's where when whose which who")


def explicit_question(text: str, p: Problem):
    require(p.query < len(p.tokens) and p.tokens[p.query] in ("how", "what", "what's"), "missing_question")
    require(sum(t in _WH for t in p.tokens) == 1 and text.count("?") <= 1, "question_count")
    require(not _UNPARSED.search(text.replace("’", "'")), "unparsed")
    require(not set(p.tokens) & _UNRESOLVED, "unresolved")
    require("?" not in text.strip()[:-1], "trailing_request")


@dataclass(frozen=True)
class ReviewModel:
    factored: Factored
    controls: dict[str, Edges]
    threshold: float

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text())
        require(d.get("format") == "arithmetic_heads_v1" and 0 <= d["threshold"] <= 1, "format")
        controls = {k: Edges(**v) for k, v in d["controls"].items()}
        heads = {k: Edges(**v) for k, v in d["factored"].items()}
        return cls(Factored(**heads), controls, d["threshold"])

    def propose(self, text: str, p: Problem, *, calibrated=True) -> Selection:
        explicit_question(text, p)
        choice = self.factored.predict(p, 1)
        if calibrated:
            require(choice.confidence > self.threshold, "confidence")
        check = self.factored.predict(p, 0)
        require(check.expression == choice.expression, "disagreement")
        return choice


@lru_cache(maxsize=1)
def review_model() -> ReviewModel:
    return ReviewModel.load(_PATH)


def inspect_arithmetic(
    text: str, *, history=(), final=True, uncertain=False, alternatives=()
) -> Selection | None:
    if history or not final or uncertain or len(alternatives) > 8 or any(t != text for t in alternatives):
        return None
    try:
        p = parse_story(text)
        return review_model().propose(text, p)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None
