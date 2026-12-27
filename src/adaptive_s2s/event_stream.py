import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .acoustic_tokens import LOCAL_EVENTS
from .affect_runtime import AffectStream
from .causal_prosody import extract_causal_frames
from .continuous_events import CueHead
from .delivery_model import SAMPLES
from .event_evidence import alerts
from .overlap_encoder import OverlapEncoder
from .segmented_tone import RecentToneStream
from .types import Word


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class EventProfile:
    head: CueHead
    encoder: str
    cuts: tuple[float | None, float | None]

    def __post_init__(self):
        if len(self.cuts) != 2 or any(
            v is not None and (type(v) not in (float, int) or not 0 < v <= 1)
            for v in self.cuts
        ):
            raise ValueError("Expected two thresholds or disabled events")
        self.head.requires_grad_(False).eval()

    @staticmethod
    def record(bundle, weights, cuts):
        return {
            "schema": 1,
            "graph": digest(bundle / "ticks.onnx"),
            "readout": digest(bundle / "readout.pt"),
            "weights": digest(weights),
            "lag": 2,
            "step": OverlapEncoder.step,
            "prior": OverlapEncoder.prior,
            "events": list(LOCAL_EVENTS[:2]),
            "cuts": list(cuts),
        }

    @classmethod
    def load(cls, path, encoder):
        path = Path(path)
        bundle = Path(encoder)
        weights = path.with_name("small_temporal.pt")
        row = json.loads(path.read_bytes())
        if not bundle.is_dir() or row != cls.record(bundle, weights, row["cuts"]):
            raise ValueError(
                "Event profile requires its original encoder, readout and head"
            )
        data = torch.load(weights, map_location="cpu", weights_only=True)
        if (
            data["meta"]["arm"] != "small_temporal"
            or data["config"]["name"] != "temporal"
        ):
            raise ValueError("Expected a temporal event detector")
        head = CueHead(**data["config"])
        head.load_state_dict(data["state"])
        if (
            not all(v.isfinite().all() for v in head.state_dict().values())
            or not (head.scale > 0).all()
        ):
            raise ValueError("Invalid event detector")
        return cls(head, row["graph"], tuple(row["cuts"]))


def emitted(tokens, scores, cuts):
    if scores.shape != (len(tokens), 2):
        raise ValueError("Scores must correspond to completed tokens")
    result = []
    for cue, values, cut in zip(LOCAL_EVENTS[:2], scores.T, cuts, strict=True):
        for i in alerts(values.detach().cpu().numpy(), cut):
            tick = tokens[i]
            result.append(
                {
                    "event": cue,
                    "word_index": tick["word_index"],
                    "start_ms": tokens[i - 1]["start_ms"],
                    "end_ms": tick["end_ms"],
                    "available_ms": tick["available_ms"],
                    "score": float(min(values[i - 1], values[i])),
                }
            )
    return sorted(result, key=lambda row: row["available_ms"])


def anchors(words, idx, middle):
    if idx is not None:
        return [idx] if type(idx) is int and 0 <= idx < len(words) else []
    left = [i for i, w in enumerate(words) if 0 <= middle - w["end"] * 1000 <= 480]
    right = [i for i, w in enumerate(words) if 0 <= w["start"] * 1000 - middle <= 480]
    if left and right and left[-1] + 1 == right[0]:
        return [left[-1], right[0]]
    return []


def delivery_hint(turn):
    trace = turn.acoustic_units
    if not trace or turn.evidence != "good":
        return ""
    text = " ".join(word["text"].strip() for word in trace["words"])
    if " ".join(turn.transcript.split()) != text:
        return ""
    for alert in reversed(trace.get("alerts", [])):
        idx = alert["word_index"]
        if alert["event"] not in LOCAL_EVENTS[:2]:
            continue
        middle = (alert["start_ms"] + alert["end_ms"]) // 2
        indices = anchors(trace["words"], idx, middle)
        if not indices:
            continue
        spans = [
            [s for s in turn.spans if s.word_start <= i + 1 <= s.word_end]
            for i in indices
        ]
        if not all(
            group and all(s.evidence == "good" for s in group) for group in spans
        ):
            continue
        position = f"{middle}ms"
        if idx is not None and alert["event"] == "filled_pause":
            word = trace["words"][idx]["text"].strip().casefold().strip(".,?!…;:")
            if re.fullmatch(r"(?:u+h*m+|u+h+|e+r+(?:m+)?)", word):
                position = f"w{idx + 1}"
        return f"heard={alert['event']}@{position}"
    return ""


class EventStream(RecentToneStream):
    def __init__(self, runtime, profile, *, recent=False, bounded=False):
        super().__init__(runtime)
        units = runtime.units
        if (
            not units
            or runtime.stem
            or not units.events
            or units.lag != 2
            or units.encoder_sha != profile.encoder
            or runtime.model.cfg.width != len(profile.head.center)
        ):
            raise ValueError(
                "Event stream needs matching two-tick units and a causal acoustic model"
            )
        self.profile = profile
        self.recent = recent
        self.bounded = bounded
        self.encoder = OverlapEncoder(runtime.model)
        self.event_segments = []

    def _update(self, x, hidden, seen):
        begin = self.encoder.step - self.encoder.prior
        end = seen + hidden.size(1)
        shared = max(0, min(end, self.encoder.step) - seen)
        if shared:
            self.event_segments.append(hidden[:, :shared])
            warm = max(0, begin - seen)
            if warm < shared:
                _, self.encoder.state = self.runtime.model.encode(
                    x[:, 4 * warm : 4 * shared], self.encoder.state
                )
        if shared < hidden.size(1):
            self.event_segments.append(self.encoder.encode(x[:, 4 * shared :]))

    @torch.inference_mode()
    def push(self, audio):
        if (
            audio.ndim != 1
            or not len(audio)
            or len(audio) % SAMPLES
            or not np.isfinite(audio).all()
        ):
            raise ValueError("Expected complete finite mono ticks")
        frames, aux, self.acoustic = extract_causal_frames(audio, self.acoustic)
        x = torch.from_numpy(frames)[None]
        if self.bounded:
            hidden = self.encoder.encode(x)
            self.event_segments.append(hidden)
        else:
            hidden, self.state = self.runtime.model.encode(x, self.state)
            self._update(x, hidden, self.samples // SAMPLES)
        self.segments.append(hidden)
        self.voicing.append(aux["f0"] > 0)
        self.confidence.append(aux["evidence"])
        self.samples += len(audio)
        self.audio.append(audio.copy())

    def complete(self, audio):
        if self.samples and not np.array_equal(
            np.concatenate(self.audio), audio[: self.samples]
        ):
            return type(self)(
                self.runtime, self.profile, recent=self.recent, bounded=self.bounded
            ).complete(audio)
        return super().complete(audio)

    def predict(self, end_tick):
        if self.recent:
            return super().predict(end_tick)
        return AffectStream.predict(self, end_tick)

    @torch.inference_mode()
    def align(self, words):
        if not self.segments:
            return None
        hidden = torch.cat(self.segments, dim=1)[0]
        units = self.runtime.units
        events = hidden[None] if self.bounded else torch.cat(self.event_segments, dim=1)
        scores = self.profile.head(events)[0, units.lag :].sigmoid()
        timings = [Word(text, float(a), float(b)) for text, a, b in words]
        result = units.timeline(hidden, timings, cue_scores=scores)
        result["alerts"] = emitted(result["tokens"], scores, self.profile.cuts)
        return self.runtime.add_word_affect(result, hidden, len(hidden))
