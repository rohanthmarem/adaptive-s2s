from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from .acoustic_tokens import TICK_MS, AcousticUnits
from .causal_frontend import CausalSpeechStem
from .causal_prosody import (
    AFFECT_LABELS,
    AFFECT_VA_ANCHORS,
    CAUSAL_FEATURES,
    RANKING_AXES,
    CausalAcousticState,
    extract_causal_frames,
)
from .delivery_model import SAMPLES, STEPS
from .speaker_change import SpeakerChange
from .streaming_affect import EncoderConfig, StreamingAffect
from .types import Word


def load_model(checkpoint: dict):
    model = StreamingAffect(EncoderConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["weights"])
    return model.requires_grad_(False).eval()


class AffectRuntime:
    def __init__(self, model: StreamingAffect, calibration: dict | None = None, stem: CausalSpeechStem | None = None,
                 rank_fusion: dict | None = None, units: AcousticUnits | None = None,
                 speaker_change: SpeakerChange | None = None):
        self.model = model.eval()
        self.units = units
        self.speaker_change = speaker_change
        if units and units.weight.size(1) != model.cfg.width:
            raise ValueError("Acoustic vocabulary does not match the encoder width")
        self.stem = stem.eval() if stem is not None else None
        if model.cfg.features != CAUSAL_FEATURES + (stem.projection.out_features if stem is not None else 0):
            raise ValueError("Checkpoint has incompatible acoustic features")
        params = calibration or {}
        self.temperature = float(params.get("temperature", 1.0))
        self.bias = torch.tensor(params.get("bias", [0.0] * 8), dtype=torch.float32)
        self.listener_weight = float(params.get("listener_weight", 0.0))
        self.tone_threshold = float(params.get("tone_threshold", 0.0))
        if not 0 <= self.tone_threshold <= 1:
            raise ValueError("Tone threshold must be a probability")
        if not (0 < self.temperature < float("inf") and 0 <= self.listener_weight <= 1):
            raise ValueError("Invalid affect calibration")
        if self.bias.shape != (len(AFFECT_LABELS),) or not self.bias.isfinite().all():
            raise ValueError("Invalid affect class biases")
        self.anchors = torch.tensor([AFFECT_VA_ANCHORS[k] for k in AFFECT_LABELS])
        self.rank_fusion = rank_fusion
        if rank_fusion is not None:
            if not rank_fusion.get("base_sha"):
                raise ValueError("Missing v5 identity for ranking fusion")
            for axis in RANKING_AXES:
                recipe = rank_fusion[axis]
                vector = recipe["direction"]
                if vector.shape != (model.cfg.width * 2,) or not vector.isfinite().all():
                    raise ValueError("Invalid ranking vector")
                if not 0 < recipe["base"] < float("inf") or not np.isfinite(recipe["bias"]):
                    raise ValueError("Invalid ranking affine coefficients")

    @classmethod
    def load(cls, path: Path):
        if path.is_dir():
            from .affect_onnx import load_bundle

            return load_bundle(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        return cls.from_checkpoint(checkpoint)

    @classmethod
    def from_checkpoint(cls, checkpoint: dict):
        stem = None
        if "stem" in checkpoint:
            stem = CausalSpeechStem(checkpoint["stem"]["projection.weight"].shape[0])
            stem.load_state_dict(checkpoint["stem"])
        return cls(load_model(checkpoint), checkpoint.get("calibration"), stem, checkpoint.get("rank_fusion"))

    def stream(self):
        return AffectStream(self)

    def probabilities(self, hidden: torch.Tensor, mask: torch.Tensor):
        features = self.model.pool(hidden, mask)
        scores = torch.lerp(self.model.head(features), self.model.listener(features), self.listener_weight)
        return torch.softmax(scores / self.temperature + self.bias, dim=-1)

    def describe(self, probs: torch.Tensor):
        valence, arousal = (probs @ self.anchors).tolist()
        return {"probs": dict(zip(AFFECT_LABELS, probs.tolist(), strict=True)), "valence": valence, "arousal": arousal}

    def predict(self, hidden: torch.Tensor):
        mask = torch.ones(hidden.shape[:2], dtype=torch.bool)
        return self.describe(self.probabilities(hidden, mask)[0])

    @torch.inference_mode()
    def window_probabilities(self, hidden, spans):
        if hidden.ndim != 2 or any(not 0 <= a < b <= len(hidden) for a, b in spans):
            raise ValueError("Expected completed, nonempty spans")
        if not spans:
            return hidden.new_empty((0, len(AFFECT_LABELS)))
        results = []
        for start in range(0, len(spans), 64):
            first, end = torch.tensor(spans[start:start + 64]).T
            offsets = torch.arange(int((end - first).max()))
            ticks = first[:, None] + offsets
            valid = ticks < end[:, None]
            batch = hidden[ticks.masked_fill(~valid, 0)]
            results.append(self.probabilities(batch, valid))
        return torch.cat(results)

    def timeline(self, hidden: torch.Tensor, words: list[Word], units: AcousticUnits):
        return self.add_word_affect(units.timeline(hidden, words), hidden, len(hidden))

    def add_word_affect(self, result, history, ticks, *, stride=0, overlap=0):
        spans, covered = [], []
        for word in result["words"]:
            end = min(ticks, int((word["end"] * 1000 + 1e-6) // TICK_MS))
            if end * TICK_MS <= word["start"] * 1000 + 1e-6:
                continue
            window = max(0, (end - overlap - 1) // stride) if stride else 0
            start = max(window * stride, end - 32)
            offset = window * overlap
            spans.append((offset + start, offset + end))
            covered.append((word, start, end))
        probabilities = self.window_probabilities(history, spans)
        for (word, a, b), probs in zip(covered, probabilities, strict=True):
            word["affect"] = {"pool_start_ms": a * TICK_MS, "pool_end_ms": b * TICK_MS, **self.describe(probs)}
        return result


class BridgeTicks(NamedTuple):
    hidden: torch.Tensor
    energy: torch.Tensor
    quality: torch.Tensor


def tick_energy(samples: np.ndarray) -> np.ndarray:
    wave = np.asarray(samples, dtype=np.float32).reshape(-1, SAMPLES)
    return np.sqrt(np.mean(wave * wave, axis=1) + 1e-8)


class AffectStream:
    tick_samples = SAMPLES

    def __init__(self, runtime: AffectRuntime):
        self.runtime = runtime
        self.acoustic = CausalAcousticState()
        self.state = None
        self.waveform_tail = None
        self.samples = 0
        self.audio = []
        self.segments = []
        self.voicing = []
        self.confidence = []

    @torch.inference_mode()
    def push(self, audio: np.ndarray):
        if not len(audio) or len(audio) % SAMPLES:
            raise ValueError("Push complete 80 ms ticks")
        frames, aux, self.acoustic = extract_causal_frames(audio, self.acoustic)
        x = torch.from_numpy(frames)[None]
        if self.runtime.stem is not None:
            waveform = torch.as_tensor(audio, dtype=torch.float32)[None]
            local, self.waveform_tail = self.runtime.stem(waveform, self.waveform_tail)
            x = torch.cat((x, local), dim=2)
        hidden, self.state = self.runtime.model.encode(x, self.state)
        self.segments.append(hidden)
        self.voicing.append(aux["f0"] > 0)
        self.confidence.append(aux["evidence"])
        self.samples += len(audio)
        self.audio.append(audio.copy())

    def complete(self, audio: np.ndarray):
        stop = len(audio) // SAMPLES * SAMPLES
        if self.samples and not np.array_equal(np.concatenate(self.audio), audio[: self.samples]):
            return type(self)(self.runtime).complete(audio)
        if stop > self.samples:
            self.push(audio[self.samples : stop])
        return self

    def voice_frames(self):
        if not self.confidence:
            return np.empty(0, bool), np.empty(0, np.float32)
        return np.concatenate(self.voicing), np.concatenate(self.confidence)

    def bridge_ticks(self) -> BridgeTicks:
        if not self.segments:
            raise ValueError("An audio prefix needs at least one complete 80 ms tick")
        hidden = torch.cat(self.segments, dim=1)[0].float()
        energy = np.concatenate([tick_energy(audio) for audio in self.audio])
        quality = (2 * np.concatenate(self.confidence) - 1).reshape(-1, STEPS).mean(axis=1)
        if len(hidden) != len(energy) or len(quality) != len(hidden):
            raise ValueError("Audio prefix and hidden ticks disagree")
        return BridgeTicks(hidden, torch.from_numpy(energy), torch.from_numpy(quality))

    def change_probability(self) -> float | None:
        head = self.runtime.speaker_change
        return head.probability(self.segments) if head is not None else None

    @torch.inference_mode()
    def predict(self, end_tick: int):
        if not self.segments or end_tick < 1:
            return None
        return self.runtime.predict(torch.cat(self.segments, dim=1)[:, :end_tick])

    @torch.inference_mode()
    def align(self, words):
        units = self.runtime.units
        if not units or not self.segments:
            return None
        timings = [Word(text, float(start), float(end)) for text, start, end in words]
        return self.runtime.timeline(torch.cat(self.segments, dim=1)[0], timings, units)

    @torch.inference_mode()
    def ranking(self, base: dict[str, float]):
        mix = self.runtime.rank_fusion
        if mix is None or not self.segments:
            return base
        h = torch.cat(self.segments, dim=1)
        pooled = self.runtime.model.pool(h, torch.ones(h.shape[:2], dtype=torch.bool))[0]
        result = base.copy()
        for axis in RANKING_AXES:
            row = mix[axis]
            raw = base[f"{axis}_logit"] * row["base"] + torch.dot(pooled, row["direction"]) + row["bias"]
            result[f"{axis}_logit"] = float(raw)
            result[f"{axis}_score"] = float(raw.sigmoid())
        return result
