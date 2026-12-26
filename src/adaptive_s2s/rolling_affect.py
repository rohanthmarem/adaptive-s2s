import numpy as np
import torch

from .acoustic_tokens import TICK_MS, AcousticUnits
from .affect_runtime import AffectRuntime, AffectStream
from .delivery_model import SAMPLES
from .types import Word


class RollingAffect:
    def __init__(self, runtime: AffectRuntime, stride: int = 16, overlap: int = 16):
        if not 0 < overlap <= stride:
            raise ValueError("Expected at most two simultaneous windows")
        self.runtime = runtime
        self.stride = stride
        self.overlap = overlap
        self.active: list[AffectStream] = []
        self.finished: list[torch.Tensor] = []
        self.ticks = 0

    @torch.inference_mode()
    def push(self, audio: np.ndarray):
        if not len(audio) or len(audio) % SAMPLES:
            raise ValueError("Push complete 80 ms ticks")
        size = self.stride + self.overlap
        while len(audio):
            phase = self.ticks % self.stride
            if not phase:
                self.active.append(self.runtime.stream())
            oldest = self.active[0]
            count = min(self.stride - phase, size - oldest.samples // SAMPLES, len(audio) // SAMPLES)
            chunk, audio = audio[:count * SAMPLES], audio[count * SAMPLES:]
            for stream in self.active:
                stream.push(chunk)
            self.ticks += count
            if oldest.samples == size * SAMPLES:
                self.finished.append(torch.cat(oldest.segments, 1)[0])
                self.active.pop(0)

    @torch.inference_mode()
    def timeline(self, words: list[Word], units: AcousticUnits) -> dict:
        if units.events and units.events.start + units.lag > self.overlap:
            raise ValueError("Insufficient overlap for the event readout")
        windows = self.finished.copy()
        if self.ticks > len(windows) * self.stride + (self.overlap if windows else 0):
            windows.append(torch.cat(self.active[0].segments, 1)[0])
        if windows:
            history = torch.cat(windows)
            hidden = torch.cat([windows[0], *(w[self.overlap:] for w in windows[1:])])
        else:
            history = hidden = units.weight.new_empty((0, units.weight.size(1)))
        if len(hidden) != self.ticks:
            raise RuntimeError("Incomplete rolling history")
        result = units.timeline(hidden, words)
        result["context"] = {"stride_ms": self.stride * TICK_MS, "overlap_ms": self.overlap * TICK_MS}
        return self.runtime.add_word_affect(result, history, self.ticks, stride=self.stride, overlap=self.overlap)
