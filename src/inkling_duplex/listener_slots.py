import numpy as np
import torch

from adaptive_s2s.affect_runtime import SAMPLES, BridgeTicks
from adaptive_s2s.fused_listener import FusedListener, ListenerSession, Readout
from adaptive_s2s.listener_reference import pool


def center(scores: torch.Tensor):
    if scores.shape != (3, 8) or scores.dtype != torch.float32 or not torch.isfinite(scores).all():
        raise ValueError("Need three finite calibrated eight-channel scores")
    values = scores.mean(dim=0)
    return values - values.mean()


def _validate(ensemble, width):
    if len(ensemble) != 3 or any(len(r.mean) != 2 * width for r in ensemble):
        raise ValueError("Need all three compatible listener heads")


class ListenerSlots:
    def __init__(self, model: FusedListener, heads: list[Readout], anchor_heads=None):
        self.model = model
        self.heads = tuple(heads)
        self.anchor_heads = tuple(anchor_heads) if anchor_heads is not None else ()
        _validate(self.heads, model.width)
        if anchor_heads is not None:
            _validate(self.anchor_heads, model.anchor.cfg.width)

    def stream(self):
        return ListenerTurn(self)


class ListenerTurn:
    def __init__(self, runtime):
        self.audio = runtime.model.stream()
        self.session = ListenerSession(runtime.model, runtime.heads)
        self.anchor_heads = runtime.anchor_heads
        self.full = []
        self.anchor = []

    @torch.inference_mode()
    def push(self, pcm):
        if (
            pcm.ndim != 1
            or pcm.dtype != np.float32
            or not len(pcm)
            or len(pcm) % SAMPLES
            or not np.isfinite(pcm).all()
        ):
            raise ValueError("Expected finite mono PCM in complete ticks")
        for block in pcm.reshape(-1, SAMPLES):
            self.audio.push(block)
            self.full.append(center(self.session.score(self.audio)))
            if self.anchor_heads:
                ticks = torch.cat(self.audio.anchors).numpy()
                summary = pool(ticks, np.array([len(ticks)]))[0]
                scores = []
                for r in self.anchor_heads:
                    z = torch.from_numpy(r.normalize(summary))[None]
                    scores.append(r.head(z, torch.zeros_like(z)) * r.temperature_scale)
                self.anchor.append(center(torch.cat(scores)))

    def raw_ticks(self):
        return self.audio.bridge_ticks()

    def _ticks(self, cues):
        if not cues:
            raise ValueError("Requested cue stream unavailable")
        _, energy, quality = self.raw_ticks()
        return BridgeTicks(torch.stack(cues), energy, quality)

    def anchor_ticks(self):
        return self._ticks(self.anchor)

    def bridge_ticks(self):
        return self._ticks(self.full)
