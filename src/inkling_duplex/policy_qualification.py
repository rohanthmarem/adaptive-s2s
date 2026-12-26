from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .policy import ReplyPlan, ReplyTurn
from .policy_check import ContourScore
from .policy_planner import LinearScore, planner_guard, text_features, tokens

_CATEGORIES = {
    "affirm": "yeah yes yep right ok okay kay sure good true fine correct mmhmm yup agreed absolutely exactly definitely certainly perfectly clear alright great cool nice interesting mhm",
    "deny": "no nah nope never not don't didn't won't wouldn't can't couldn't isn't aren't",
    "filler": "um uh er erm ah hm hmm mm huh oh well sorry pardon",
    "condition": "but though although except unless instead even however otherwise when if depends depending provided while maybe rather",
    "doubt": "maybe perhaps probably possibly dunno know unsure uncertain sure certain difficult hard complicated confusing depends likely idea clue problem tricky wrong strange unclear weird odd",
    "hedge": "think guess suppose assume expect imagine believe reckon feel wonder say seems seem looks appears quite might would may could should probably sorta kinda somewhat apparently actually basically",
    "question": "how why which where who when what",
    "first_person": "i i'm i'd i've me my we we're we'd we've our us",
    "second_person": "you you're your you'll",
    "qualifier": "all any really quite sort kind little like thing mean actually generally always exactly else",
}
_FORMS = {key: frozenset(value.split()) for key, value in _CATEGORIES.items()}


def qualification_words(text: str) -> dict[str, float]:
    features = text_features(text)
    words = tokens(text)
    for name, forms in _FORMS.items():
        if not forms.isdisjoint(words):
            features["any:" + name] = 1.0
            features["initial:" + name] = float(words[0] in forms)
            features["ending:" + name] = float(words[-1] in forms)
    return features


def _channels(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 2 or frames.shape[1] != 42:
        raise ValueError("Expected 20 ms causal frames with 42 channels")
    return frames[:, -10:].astype(np.float64, copy=False)


def _previous_features(before: np.ndarray | None, current_level: float) -> dict[str, float]:
    if before is None or len(before) < 30:
        return {}
    prior = _channels(before[-100:])
    if not np.isfinite(prior).all() or np.max(np.abs(prior)) > 4:
        return {}
    heard = np.flatnonzero((prior[:, 4] > 0) & (prior[:, 0] > 0) & (prior[:, 5] > 0.05))
    gap = len(prior) - 1 - heard[-1] if len(heard) else len(prior)
    features = {
        "prior_gap": math.log1p(gap),
        "prior_pause": float(gap >= 12),
        "prior_level_change": current_level - prior[-25:, 0].mean(),
        "prior_fade": prior[-50:-25, 0].mean() - prior[-10:, 0].mean(),
    }
    for n in (10, 25, 75):
        features[f"prior_energy{n}"] = prior[-n:, 0].mean()
        features[f"prior_evidence{n}"] = prior[-n:, 9].mean()
        features[f"prior_voicing{n}"] = (prior[-n:, 4] > 0).mean()
    return features


def qualification_voice(
    text: str,
    frames: np.ndarray | None,
    *,
    before: np.ndarray | None = None,
    evidence: str = "missing",
) -> dict[str, float]:
    if evidence != "good" or frames is None or len(frames) < 7:
        return {}
    x = _channels(frames)
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 4:
        return {}
    voiced = x[:, 4] > 0
    ids = np.flatnonzero(voiced)
    strength = (x[:, 5] + 1) * 0.5
    quality = (x[:, 9] + 1) * 0.5
    if len(ids) < 4 or strength[ids].mean() < 0.48 or quality.max() < 0.12:
        return {}
    words = tokens(text)
    if not words:
        return {}
    third = len(x) // 3
    gaps = np.diff(ids) - 1
    pitch = x[ids, 1] * 9
    relative = x[ids, 2] * 5
    energy = x[:, 0] * 12
    tilt = x[:, 6]
    start, end = pitch[:3].mean(), pitch[-3:].mean()
    median = np.median(pitch)
    features = {
        "duration": math.log(len(x)),
        "voiced": math.log(len(ids)),
        "word_duration": math.log(len(x) / len(words)),
        "letter_duration": math.log(len(x) / sum(map(len, words))),
        "tail": math.log(len(x) - ids[-1]),
        "attack": math.log1p(ids[0]),
        "voiced_ratio": voiced.mean(),
        "voiced_start": voiced[:third].mean(),
        "voiced_end": voiced[-third:].mean(),
        "longest_gap": math.log1p(gaps.max()),
        "pauses": (gaps >= 5).sum() / len(words),
        "quiet": (energy < 0).mean(),
        "quiet_start": (energy[:third] < 0).mean(),
        "voiced_runs": (1 + (gaps > 0).sum()) / len(words),
        "level": energy.mean(),
        "level_std": energy.std(),
        "level_change": energy[-third:].mean() - energy[:third].mean(),
        "level_floor": np.percentile(energy, 10),
        "strength": strength.mean(),
        "tilt": tilt.mean(),
        "tilt_change": tilt[-third:].mean() - tilt[:third].mean(),
        "quality": quality.mean(),
        "pitch": np.median(relative),
        "pitch_start": np.median(relative[:4]),
        "pitch_end": np.median(relative[-4:]),
        "pitch_spread": pitch.std(),
        "change": end - start,
        "end": end - median,
        "start": start - median,
        "motion": np.abs(np.diff(pitch)).clip(0, 3).mean(),
        "rank": (pitch <= end).mean(),
        "rise": np.diff(pitch)[-9:].clip(-2, 2).sum(),
    }
    features.update(_previous_features(before, x[:, 0].mean()))
    return {key: float(value) for key, value in features.items()}


@dataclass(frozen=True)
class QualificationPlanner:
    uncertain: LinearScore
    partial: LinearScore
    voice: ContourScore
    threshold: float

    def __post_init__(self):
        if not math.isfinite(self.threshold):
            raise ValueError("Invalid qualification cutoff")

    @classmethod
    def from_file(cls, path: Path | str) -> QualificationPlanner:
        data = json.loads(Path(path).read_text())
        voice = data["voice"]
        voice["model"] = LinearScore(**voice["model"])
        return cls(
            LinearScore(**data["uncertain"]),
            LinearScore(**data["partial"]),
            ContourScore(**voice),
            data["threshold"],
        )

    def adjustment(self, features: dict[str, float]) -> float:
        if not features:
            return 0.0
        return self.voice(self.voice.means | features)

    def score(
        self,
        text: str,
        frames: np.ndarray | None = None,
        *,
        before: np.ndarray | None = None,
        evidence: str = "missing",
    ) -> float:
        words = qualification_words(text)
        base = float(np.logaddexp(self.uncertain(words), self.partial(words)))
        voice = qualification_voice(text, frames, before=before, evidence=evidence)
        return base + self.adjustment(voice)

    def plan(
        self,
        text: str,
        frames: np.ndarray | None = None,
        *,
        before: np.ndarray | None = None,
        evidence: str = "missing",
        history: Sequence[str] = (),
        mode: str = "fused",
    ) -> ReplyPlan:
        if mode not in ("fused", "text", "none"):
            raise ValueError(f"Unknown qualification mode {mode}")
        turn = ReplyTurn.parse(text)
        if protected := planner_guard(turn, history):
            return protected
        if mode == "none":
            return turn.plan("plain")
        score = self.score(turn.clean, frames if mode == "fused" else None, before=before, evidence=evidence)
        return turn.plan("tentative" if score >= self.threshold else "plain")
