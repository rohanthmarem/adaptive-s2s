from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .policy import ReplyPlan, ReplyTurn
from .policy_check import CheckPlanner
from .policy_check_hidden import HiddenCheckPlanner, fingerprint
from .policy_planner import planner_guard

CHECK_POLICIES = ("check-hidden", "check-contour", "check-text")


def completed_prefix(segments, ticks):
    prefix = []
    for segment in segments:
        if ticks <= 0:
            break
        take = min(ticks, segment.shape[1])
        prefix.append(segment[:, :take])
        ticks -= take
    if ticks:
        raise ValueError("Missing hidden steps at the requested speech boundary")
    return tuple(prefix)


@dataclass(frozen=True)
class CheckDecision:
    plan: ReplyPlan
    evidence: str
    speech_samples: int
    encoded_ticks: int
    context: tuple[str, ...]

    def for_turn(self, text, history):
        if self.context != (*history, text):
            raise ValueError("Question plan belongs to a different turn")
        return self.plan

    def trace(self):
        return {
            "action": self.plan.action,
            "evidence": self.evidence,
            "speech_samples": self.speech_samples,
            "speech_ticks": self.speech_samples // 1280,
            "encoded_ticks": self.encoded_ticks,
        }


@dataclass(frozen=True)
class CheckPolicy:
    mode: str
    base: CheckPlanner
    projection: HiddenCheckPlanner | None
    graph: str | None
    baseline_sha256: str
    sidecar_sha256: str | None

    @classmethod
    def load(cls, mode, checkpoint, baseline, encoder):
        if mode not in CHECK_POLICIES:
            raise ValueError("Unknown question policy")
        if mode == "check-hidden" and not checkpoint:
            raise ValueError("check-hidden needs a bound planner checkpoint")
        if not checkpoint:
            return cls(mode, CheckPlanner.from_file(baseline), None, None, fingerprint(baseline), None)
        if not encoder or not Path(encoder).is_dir():
            raise ValueError("A bound question planner requires an exported ONNX affect encoder directory")
        payload = Path(checkpoint).read_bytes()
        data = json.loads(payload)
        head = HiddenCheckPlanner.from_bound(data, encoder=encoder, baseline=baseline)
        train = json.loads(Path(baseline).read_bytes()).get("selection", {}).get("train_sha256")
        if not train or train != data.get("train_sha256"):
            raise ValueError("Projection and baseline use different training splits")
        binding = data.get("binding")
        replay = binding.get("train_replay") if isinstance(binding, dict) else None
        count = replay.get("n") if isinstance(replay, dict) else None
        if type(count) is not int or count <= 0:
            raise ValueError("Missing encoder binding. Export a sidecar with policy_check_bind.py")
        return cls(
            mode,
            head.base,
            head,
            data["graph_sha256"],
            data["baseline_sha256"],
            hashlib.sha256(payload).hexdigest(),
        )

    def identity(self):
        return {
            "mode": self.mode,
            "sidecar_sha256": self.sidecar_sha256,
            "baseline_sha256": self.baseline_sha256,
            "graph_sha256": self.graph,
        }

    def begin(self, prosody):
        if self.mode != "check-text" and prosody is None:
            raise ValueError("Acoustic checks need final speech evidence")
        affect = getattr(prosody, "affect", None)
        if self.projection:
            model = getattr(affect, "model", None)
            path = getattr(getattr(model, "engine", None), "_model_path", None)
            if not path or fingerprint(path) != self.graph:
                raise ValueError("Active affect runtime differs from the bound graph")
            if model.cfg.features != 42 or model.cfg.width != self.projection.combined.direction.size:
                raise ValueError("Active affect runtime has incompatible dimensions")
        if affect is not None and (
            not callable(getattr(prosody, "reset", None))
            or not callable(getattr(getattr(prosody, "state", None), "clone", None))
        ):
            raise ValueError("Streaming question plans require resettable, speculative prosody state")
        if hasattr(prosody, "reset"):
            prosody.reset()

    def decide(self, text, history, span, audio, speech_samples, stream):
        evidence = getattr(span, "evidence", "missing")
        ticks = stream.samples // stream.tick_samples if stream is not None else 0
        if not 0 <= speech_samples <= len(audio):
            raise ValueError("Speech endpoint outside the current utterance")
        if self.mode == "check-text" or evidence != "good":
            plan = self.base.plan(text, mode="text", history=history)
        elif protected := planner_guard(ReplyTurn.parse(text), history):
            plan = protected
        else:
            from adaptive_s2s.causal_prosody import extract_causal_frames

            frames = extract_causal_frames(audio[:speech_samples])[0]
            if self.mode == "check-hidden":
                if stream is None or ticks != len(audio) // 1280:
                    raise ValueError("Missing or incomplete turn-local affect stream")
                prefix = completed_prefix(stream.segments, len(frames) // 4)
                plan = self.projection.plan(text, prefix, frames=frames, history=history, evidence=evidence)
            else:
                plan = self.base.plan(text, frames, history=history, evidence=evidence)
        return CheckDecision(plan, evidence, speech_samples, ticks, (*history, text))


def decide_check(settings, history, text, span, audio, stream, *, end_s, last_voice):
    if settings.check is None:
        return None
    prior = [turn.text.replace("<|", "< |") for turn in history]
    trailing = max(0, int(end_s * 16000) - int(last_voice * 16000))
    stop = max(0, len(audio) - trailing)
    return settings.check.decide(text, prior, span, audio, stop, stream)
