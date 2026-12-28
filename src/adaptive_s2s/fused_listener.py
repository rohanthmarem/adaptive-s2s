from dataclasses import dataclass

import numpy as np
import torch

from .affect_runtime import SAMPLES, BridgeTicks, tick_energy
from .causal_prosody import CausalAcousticState, extract_causal_frames
from .chunk_acoustics import WaveContext
from .listener_reference import ReferenceHead, Session, pool
from .streaming_affect import StreamingAffect


@dataclass(frozen=True)
class Readout:
    head: ReferenceHead
    mean: np.ndarray
    std: np.ndarray
    temperature_scale: float

    def __post_init__(self):
        if (
            not self.head.relative
            or self.mean.ndim != 1
            or self.std.shape != self.mean.shape
            or not self.mean.size
            or not np.isfinite([self.mean, self.std]).all()
            or (self.std <= 0).any()
            or not 0 < self.temperature_scale <= 10
            or self.head.classifier[0].in_features != self.mean.size * 2
        ):
            raise ValueError("Expected a calibrated relative listener head")
        self.head.eval().requires_grad_(False)

    def normalize(self, vector):
        return np.clip((vector - self.mean) / self.std, -6, 6).astype(np.float32, copy=False)


class FusedListener:
    def __init__(self, anchor: StreamingAffect, wave: WaveContext):
        self.anchor = anchor.eval().requires_grad_(False)
        self.wave = wave.eval().requires_grad_(False)
        self.width = anchor.cfg.width + wave.context.shape.width

    def stream(self):
        return FusedTurn(self)


class FusedTurn:
    def __init__(self, model):
        self.model = model
        self.acoustic = CausalAcousticState()
        self.small_cache = None
        self.wave_cache = None
        self.anchors = []
        self.frames = []
        self.energy = []
        self.quality = []
        self.sealed = False

    @torch.inference_mode()
    def push(self, audio):
        if (
            self.sealed
            or audio.ndim != 1
            or not len(audio)
            or audio.dtype != np.float32
            or len(audio) % SAMPLES
            or not np.isfinite(audio).all()
        ):
            raise ValueError("Expected complete 80 ms PCM ticks on an open turn")
        for pcm in audio.reshape(-1, SAMPLES):
            pcm = np.ascontiguousarray(pcm)
            features, extra, self.acoustic = extract_causal_frames(pcm, self.acoustic)
            hidden, self.small_cache = self.model.anchor.encode(
                torch.from_numpy(features)[None], self.small_cache
            )
            frames, self.wave_cache = self.model.wave.step(
                torch.from_numpy(pcm)[None], self.wave_cache
            )
            self.anchors.append(hidden[0])
            self.frames.append(frames[0])
            self.energy.append(tick_energy(pcm)[0])
            self.quality.append((2 * extra["evidence"] - 1).mean())

    def _states(self):
        if not self.anchors:
            raise ValueError("No complete speech tick")
        return torch.cat(self.anchors), torch.cat(self.frames)

    def bridge_ticks(self):
        anchors, frames = self._states()
        audio = frames.reshape(len(anchors), 4, -1).mean(dim=1)
        return BridgeTicks(
            torch.cat((anchors, audio), dim=1),
            torch.tensor(self.energy, dtype=torch.float32),
            torch.tensor(self.quality, dtype=torch.float32),
        )

    def vector(self):
        return np.concatenate([pool(x.numpy(), np.array([len(x)]))[0] for x in self._states()])


class ListenerSession:
    def __init__(self, model: FusedListener, heads):
        self.model = model
        self.heads = tuple(heads)
        if not self.heads or any(r.mean.shape != (2 * model.width,) for r in self.heads):
            raise ValueError("Readout does not match speech encoder")
        self.history = [Session(model.width * 2) for _ in self.heads]

    @torch.inference_mode()
    def _read(self, turn):
        if turn.model is not self.model or turn.sealed:
            raise ValueError("Turn already closed or from another listener")
        vector = turn.vector()
        rows = [r.normalize(vector) for r in self.heads]
        logits = torch.cat(
            [
                r.head(torch.from_numpy(row[None]), torch.from_numpy(past.vector()[None]))
                * r.temperature_scale
                for row, r, past in zip(rows, self.heads, self.history, strict=True)
            ]
        )
        if logits.shape != (len(self.heads), 8) or not torch.isfinite(logits).all():
            raise ValueError("Invalid listener scores")
        return logits, rows

    def score(self, turn):
        return self._read(turn)[0]

    def commit(self, turn):
        logits, rows = self._read(turn)
        for past, row in zip(self.history, rows, strict=True):
            past.push(row)
        turn.sealed = True
        return logits

    def reset(self):
        for past in self.history:
            past.reset()
