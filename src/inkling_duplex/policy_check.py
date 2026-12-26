from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .policy import ReplyPlan, ReplyTurn
from .policy_planner import LinearScore, planner_guard, text_features, tokens

_QUESTION = re.compile(
    r"^(?:well |so |but |and |oh )?(?:who|what|where|which|when|why|how|is|are|was|were|"
    r"do|did|does|have|has|could|can|will|should|would|am|aren't|isn't|didn't|don't|doesn't)\b"
)
_FINAL = frozenset(
    [
        "why",
        "when",
        "what",
        "who",
        "where",
        "right",
        "okay",
        "really",
        "yeah",
        "know",
        "huh",
        "mean",
        "me",
        "or",
        "it",
        "you",
        "they",
    ]
)
_HINT = "Answer the possible question. Confirm only known details."


def question_form(text: str) -> bool:
    return bool(_QUESTION.match(" ".join(tokens(text))))


def check_words(text: str) -> dict[str, float]:
    words = tokens(text)
    if not words:
        return {}
    features = {
        k: v
        for k, v in text_features(text).items()
        if k.startswith(("first:", "last:")) or k in ("size", "negative", "question", "repeat")
    }
    if len(words) > 1:
        features["second:" + words[1]] = 1.0
    features["question_form"] = float(question_form(text))
    features["final_tag"] = float(words[-1] in _FINAL)
    return features


def contour(frames: np.ndarray | None) -> dict[str, float]:
    if frames is None:
        return {}
    if frames.ndim != 2 or frames.shape[1] != 42:
        raise ValueError("Expected 20 ms causal frames with 42 channels")
    x = frames[-256:, -10:].astype(np.float64, copy=False)
    if len(x) < 8 or not np.isfinite(x).all() or np.max(np.abs(x)) > 4.0:
        return {}
    strength = (x[:, 5] + 1) * 0.5
    voiced = np.flatnonzero((x[:, 4] > 0) & (strength >= 0.38))
    if len(voiced) < 4 or len(voiced) < 0.07 * len(x) or len(x) - voiced[-1] > 36:
        return {}
    clarity = strength[voiced]
    if clarity.mean() < 0.51 or (x[voiced, 9].max() + 1) * 0.5 < 0.1:
        return {}
    pitch = x[voiced, 1] * 9
    energy = x[voiced, 0] * 12
    tilt = x[voiced, 6]
    median = np.median(pitch)
    end = np.median(pitch[-3:])
    gaps = np.diff(voiced)
    features = {
        "rise": end - median,
        "end": np.median(x[voiced[-3:], 2]) * 5,
        "start": np.median(pitch[:3]) - median,
        "spread": pitch.std(),
        "gap": gaps.max(),
        "voiced_fraction": len(voiced) / len(x),
        "tail": len(x) - voiced[-1] - 1,
        "energy": energy.mean(),
        "duration": math.log(len(x)),
        "voicing": math.log(len(voiced)),
        "evidence": x[voiced, 9].mean(),
        "tilt": tilt.mean(),
        "strength": clarity.mean(),
    }
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(pitch, 1, mode="edge"), 3)
    smooth = np.median(windows, axis=1)
    steps = np.diff(smooth).clip(-3, 3)
    raw = np.diff(pitch)
    for width in (4, 9):
        previous = smooth[-2 * width : -width]
        base = np.median(previous) if len(previous) else pitch[0]
        features.update(
            {
                f"rise{width}": np.clip(end - base, -6, 6),
                f"drift{width}": steps[-width:].sum(),
                f"up{width}": (raw[-width:] > 0.2).mean(),
                f"down{width}": (raw[-width:] < -0.2).mean(),
                f"rank{width}": (pitch <= np.median(smooth[-width:])).mean(),
                f"max_step{width}": steps[-width:].max(),
                f"min_step{width}": steps[-width:].min(),
                f"energy{width}": energy[-width:].mean() - energy.mean(),
                f"clarity{width}": clarity[-width:].mean() - clarity.mean(),
                f"tilt{width}": tilt[-width:].mean() - tilt.mean(),
            }
        )
    reliable = np.where((gaps <= 3) & (np.abs(raw) < 5), raw, 0)
    weighted = reliable * np.minimum(clarity[:-1], clarity[1:])
    for width in (5, 10, 15):
        delta = reliable[-width:]
        features.update(
            {
                f"stable_up{width}": (delta > 0.2).mean(),
                f"stable_down{width}": (delta < -0.2).mean(),
                f"stable_size{width}": np.abs(delta).mean(),
                f"stable_sum{width}": delta.sum(),
                f"weighted{width}": weighted[-width:].sum(),
                f"stable_max{width}": delta.max(),
            }
        )
    return {key: float(value) for key, value in features.items()}


@dataclass(frozen=True)
class ContourScore:
    model: LinearScore
    means: dict[str, float]
    scales: dict[str, float]
    clip: float

    def __post_init__(self):
        if not self.model.weights.keys() == self.means.keys() == self.scales.keys():
            raise ValueError("Contour feature schema mismatch")
        if not all(math.isfinite(num) and num > 0 for num in (self.clip, *self.scales.values())):
            raise ValueError("Invalid contour scaling")
        if not all(math.isfinite(num) for num in self.means.values()):
            raise ValueError("Invalid contour centering")

    def __call__(self, features: dict[str, float]) -> float:
        if not features:
            return 0.0
        return self.model(
            {
                k: min(self.clip, max(-self.clip, (features[k] - self.means[k]) / scale))
                for k, scale in self.scales.items()
            }
        )


@dataclass(frozen=True)
class CheckPlanner:
    text: LinearScore
    voice: ContourScore
    threshold: float
    strength: float

    def __post_init__(self):
        if not math.isfinite(self.threshold) or not 0 <= self.strength <= 2:
            raise ValueError("Invalid check planner operating point")

    @classmethod
    def from_file(cls, path: Path | str) -> CheckPlanner:
        data = json.loads(Path(path).read_text())
        voice = data["voice"]
        voice["model"] = LinearScore(**voice["model"])
        return cls(LinearScore(**data["text"]), ContourScore(**voice), data["threshold"], data["strength"])

    def score(self, text: str, frames: np.ndarray | None = None, *, evidence: str = "good") -> float:
        base = self.text(check_words(text))
        if evidence != "good" or frames is None:
            return base
        return base + self.strength * self.voice(contour(frames))

    def plan(
        self,
        text: str,
        frames: np.ndarray | None = None,
        *,
        history: Sequence[str] = (),
        mode: str = "fused",
        evidence: str = "good",
    ) -> ReplyPlan:
        if mode not in ("fused", "text", "none"):
            raise ValueError(f"Unknown check planner mode {mode}")
        turn = ReplyTurn.parse(text)
        if protected := planner_guard(turn, history):
            return protected
        if (
            mode != "none"
            and self.score(turn.clean, frames if mode == "fused" else None, evidence=evidence)
            >= self.threshold
        ):
            return ReplyPlan("answer_check", f"{turn.clean} [{_HINT}]")
        return turn.plan("plain")
