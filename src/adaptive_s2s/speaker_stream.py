from __future__ import annotations

import numpy as np
import torch

from .affect_runtime import SAMPLES, BridgeTicks, tick_energy
from .causal_prosody import CausalAcousticState, extract_causal_frames
from .chunk_acoustics import WaveContext, WaveState
from .innovation import DualScale
from .listener_reference import Session
from .speaker_views import SpeakerViews, project
from .streaming_affect import StreamingAffect

TAPS = ("early", "middle", "final")
LAYOUTS = {("small", second, *TAPS) for second in ("small", "wide_delta", "continued_delta")}


class Moments:
    def __init__(self, width):
        self.total = np.zeros(width, np.float64)
        self.squares = np.zeros(width, np.float64)
        self.n = 0

    def add(self, values):
        x = values.numpy().astype(np.float64)
        if x.ndim != 2 or not len(x) or x.shape[1:] != self.total.shape or not np.isfinite(x).all():
            raise ValueError("Invalid hidden frame block")
        self.total += x.sum(0)
        self.squares += (x * x).sum(0)
        self.n += len(x)

    def pooled(self):
        if not self.n:
            raise ValueError("No complete audio tick")
        mean = self.total / self.n
        dev = np.sqrt(np.maximum(0, self.squares / self.n - mean * mean))
        return np.concatenate((mean, dev)).astype(np.float32)


class SpeakerReadout:
    def __init__(self, names, bases, power, heads):
        self.names = tuple(names)
        self.bases = dict(bases)
        self.power = power
        self.heads = tuple(heads)
        if (
            self.names not in LAYOUTS
            or set(self.names) != set(self.bases)
            or power not in (0.0, 0.25)
            or len(self.heads) != 3
            or len({id(h) for h, _ in self.heads}) != 3
        ):
            raise ValueError("Expected a registered five-view listener and three readouts")
        self.rank = len(self.bases["small"].variance)
        self.width = len(self.names) * self.rank
        for basis in self.bases.values():
            if len(basis.mean) % 2 or len(basis.variance) != self.rank:
                raise ValueError("Unequal projection ranks or incomplete moments")
            project(basis, np.zeros((1, len(basis.mean)), np.float32), power)
        for head, alpha in self.heads:
            if (
                not isinstance(head, SpeakerViews)
                or head.rank != self.rank
                or not 0.25 <= alpha <= 3
            ):
                raise ValueError("Uncalibrated listener or mismatched projection rank")
            head.requires_grad_(False).eval()

    def vector(self, moments):
        values = {
            k: project(p, moments[k].pooled()[None], self.power)[0] for k, p in self.bases.items()
        }
        return np.concatenate([values[k] for k in self.names])

    @torch.inference_mode()
    def score(self, current, previous):
        for value in (current, previous):
            if (
                value.shape != (self.width,)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError("Invalid projected speaker state")
        rows = torch.from_numpy(current)[None], torch.from_numpy(previous)[None]
        logits = torch.stack([head(*rows)[0][0] * scale for head, scale in self.heads])
        if logits.shape != (3, 8) or not torch.isfinite(logits).all():
            raise ValueError("Non-finite calibrated listener scores")
        return logits


class SpeakerStream:
    def __init__(
        self, anchor: StreamingAffect | DualScale, wave: WaveContext, reader: SpeakerReadout
    ):
        dual = reader.names[1] != "small"
        if not isinstance(wave, WaveContext) or not isinstance(
            anchor, (DualScale, StreamingAffect)
        ):
            raise TypeError("Expected a speech stem and a causal affect encoder")
        if dual != isinstance(anchor, DualScale):
            raise ValueError("Wrong encoder for the registered speech views")
        base = anchor.anchor if dual else anchor
        if dual and not anchor.centered:
            raise ValueError("Expected a change encoder")
        self.widths = {
            k: wave.context.shape.width if k in TAPS else base.cfg.width for k in reader.bases
        }
        if any(2 * w != len(reader.bases[k].mean) for k, w in self.widths.items()):
            raise ValueError("Readouts have the wrong encoder widths")
        self.anchor = anchor.requires_grad_(False).eval()
        self.wave = wave.requires_grad_(False).eval()
        self.reader = reader

    def session(self):
        return SpeakerSession(self)

    def stream(self):
        return self.session().stream()


class SpeakerSession:
    def __init__(self, model):
        self.model = model
        self.history = Session(model.reader.width)
        self.current = None

    def stream(self):
        if self.current is not None:
            raise ValueError("Commit or cancel the previous turn")
        turn = SpeakerTurn(self)
        self.current = turn.token
        return turn

    def require_current(self, turn):
        if self.current is None or turn is None or turn.token is not self.current:
            raise ValueError("Wrong session or closed turn")

    def commit(self, turn):
        self.require_current(turn)
        scores = turn.scores()
        self.history.push(turn.vector())
        self.current = None
        return scores

    def cancel(self, turn):
        self.require_current(turn)
        self.current = None

    def reset(self):
        self.history.reset()
        self.current = None


class SpeakerTurn:
    def __init__(self, session):
        self.session = session
        self.token = object()
        self.model = session.model
        self.previous = session.history.vector()
        self.acoustic = CausalAcousticState()
        self.cache = None
        self.wave_cache = None
        self.moments = {k: Moments(w) for k, w in self.model.widths.items()}
        self._anchor = None
        self.current = None
        self.logits = None
        self.evidence = []
        self.energy = []
        self.cues = []

    @torch.inference_mode()
    def push(self, audio):
        self.session.require_current(self)
        if (
            audio.ndim != 1
            or not len(audio)
            or len(audio) % SAMPLES
            or audio.dtype != np.float32
            or not np.isfinite(audio).all()
        ):
            raise ValueError("Expected whole finite 80 ms ticks of float32 audio")
        try:
            for block in audio.reshape(-1, SAMPLES):
                self._tick(np.ascontiguousarray(block))
        except Exception:
            self.session.cancel(self)
            raise

    def _tick(self, block):
        features, extra, self.acoustic = extract_causal_frames(block, self.acoustic)
        encoded, self.cache = self.model.anchor.encode(torch.from_numpy(features)[None], self.cache)
        width = self.model.widths["small"]
        self.moments["small"].add(encoded[0, :, :width])
        self._anchor = encoded[0, -1, :width].clone()
        if self.model.reader.names[1] != "small":
            self.moments[self.model.reader.names[1]].add(encoded[0, :, width:])
        tail, state = (
            (None, None)
            if self.wave_cache is None
            else (self.wave_cache.waveform, self.wave_cache.context)
        )
        latent, tail = self.model.wave.stem.features(torch.from_numpy(block)[None], tail)
        taps, state = self.model.wave.context.step(latent, state)
        self.wave_cache = WaveState(tail, state)
        for name, states in zip(TAPS, taps, strict=True):
            self.moments[name].add(states[0])
        self.current = self.model.reader.vector(self.moments)
        self.logits = self.model.reader.score(self.current, self.previous)
        mean = self.logits.mean(0)
        self.cues.append(mean - mean.mean())
        self.energy.append(tick_energy(block)[0])
        self.evidence.append((2 * extra["evidence"] - 1).mean())

    def last_anchor(self):
        if self._anchor is None:
            raise ValueError("No completed tick")
        return self._anchor.clone()

    def vector(self):
        if self.current is None:
            raise ValueError("No completed tick")
        return self.current.copy()

    def scores(self):
        if self.logits is None:
            raise ValueError("No completed tick")
        return self.logits.clone()

    def bridge_ticks(self):
        if not self.cues:
            raise ValueError("No completed tick")
        return BridgeTicks(
            torch.stack(self.cues),
            torch.tensor(self.energy, dtype=torch.float32),
            torch.tensor(self.evidence, dtype=torch.float32),
        )
