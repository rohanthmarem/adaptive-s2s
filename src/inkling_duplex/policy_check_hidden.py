from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .policy import ReplyPlan, ReplyTurn
from .policy_check import _HINT, CheckPlanner, contour
from .policy_planner import planner_guard


@dataclass(frozen=True)
class EndProjection:
    direction: np.ndarray
    bias: float
    contour_weight: float

    def __post_init__(self):
        vector = np.array(self.direction, dtype=np.float64, copy=True)
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError("Invalid acoustic projection")
        if not math.isfinite(self.bias) or not 0 <= self.contour_weight <= 2:
            raise ValueError("Invalid acoustic calibration")
        vector.setflags(write=False)
        object.__setattr__(self, "direction", vector)

    def __call__(self, last: np.ndarray, pitch: float = 0.0) -> float:
        return self.bias + float(last @ self.direction) + self.contour_weight * pitch


def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass(frozen=True)
class HiddenCheckPlanner:
    base: CheckPlanner
    standalone: EndProjection
    combined: EndProjection

    def __post_init__(self):
        if self.standalone.contour_weight or self.standalone.direction.shape != self.combined.direction.shape:
            raise ValueError("Incompatible hidden readouts")

    @classmethod
    def from_file(cls, path: Path | str, *, encoder: Path | str, baseline: Path | str, conservative=False):
        return cls.from_bound(
            json.loads(Path(path).read_text()), encoder=encoder, baseline=baseline, conservative=conservative
        )

    @classmethod
    def from_bound(cls, data: dict, *, encoder: Path | str, baseline: Path | str, conservative=False):
        source = Path(encoder)
        if source.is_dir():
            source = source / "ticks.onnx"
        key = "graph_sha256" if source.suffix == ".onnx" else "encoder_sha256"
        if data.get(key) != fingerprint(source):
            raise ValueError("Wrong frozen encoder")
        if data["baseline_sha256"] != fingerprint(baseline):
            raise ValueError("Wrong lexical and contour baseline")

        def readout(name):
            settings = dict(data[name])
            if conservative:
                settings["bias"] += data["oof"]["lower_budget"][name]["offset"]
            return EndProjection(**settings)

        return cls(CheckPlanner.from_file(baseline), readout("standalone"), readout("combined"))

    def acoustic_delta(self, hidden, frames=None) -> float:
        if hidden is None:
            return 0.0
        count = 0
        for chunk in hidden if isinstance(hidden, (list, tuple)) else (hidden,):
            h = chunk[0] if chunk.ndim == 3 and len(chunk) == 1 else chunk
            if h.ndim != 2 or h.shape[1] != self.standalone.direction.size:
                raise ValueError("Expected one stream of 80 ms hidden steps")
            if len(h):
                count += len(h)
                last = h[-1]
        if count < 2:
            return 0.0
        end = np.asarray(last)
        if not np.isfinite(end).all() or not np.any(end):
            return 0.0
        if frames is None:
            return self.standalone(end)
        if len(frames) // 4 != count:
            raise ValueError("Hidden and acoustic endpoints disagree")
        pitch = contour(frames)
        if not pitch:
            return 0.0
        return self.combined(end, self.base.voice(pitch))

    def plan(
        self,
        text: str,
        hidden=None,
        *,
        frames: np.ndarray | None = None,
        history: Sequence[str] = (),
        mode: str = "fused",
        evidence: str = "weak",
    ) -> ReplyPlan:
        if mode != "fused":
            return self.base.plan(text, mode=mode, history=history)
        if evidence != "good" or hidden is None:
            return self.base.plan(text, mode="text", history=history)
        turn = ReplyTurn.parse(text)
        if protected := planner_guard(turn, history):
            return protected
        if self.base.score(turn.clean) + self.acoustic_delta(hidden, frames) >= self.base.threshold:
            return ReplyPlan("answer_check", f"{turn.clean} [{_HINT}]")
        return turn.plan("plain")
