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

    def windows(self) -> list[torch.Tensor]:
        windows = self.finished.copy()
        if self.ticks > len(windows) * self.stride + (self.overlap if windows else 0):
            windows.append(torch.cat(self.active[0].segments, 1)[0])
        return windows

    def timeline(self, words: list[Word], units: AcousticUnits, *, prefix: torch.Tensor | None = None) -> dict:
        return self.timeline_states(words, units, prefix=prefix)[0]

    @torch.inference_mode()
    def timeline_states(self, words: list[Word], units: AcousticUnits, *, prefix: torch.Tensor | None = None):
        if units.events and units.events.start + units.lag > self.overlap:
            raise ValueError("Insufficient overlap for the event readout")
        windows = self.windows()
        ticks = self.ticks
        if prefix is not None:
            if len(prefix) != self.stride + self.overlap or ticks <= self.overlap:
                raise ValueError("Expected one full context window followed by new speech")
            windows.insert(0, prefix)
            ticks += self.stride
        if windows:
            history = torch.cat(windows)
            hidden = torch.cat([windows[0], *(w[self.overlap:] for w in windows[1:])])
        else:
            history = hidden = units.weight.new_empty((0, units.weight.size(1)))
        if len(hidden) != ticks:
            raise RuntimeError("Incomplete rolling history")
        result = units.timeline(hidden, words)
        result["context"] = {"stride_ms": self.stride * TICK_MS, "overlap_ms": self.overlap * TICK_MS}
        trace = self.runtime.add_word_affect(result, history, ticks, stride=self.stride, overlap=self.overlap)
        return trace, hidden


class LocalToneStream(AffectStream):
    def __init__(self, runtime: AffectRuntime):
        super().__init__(runtime)
        self.local = RollingAffect(runtime)
        self.first_window = self.local.stride + self.local.overlap

    @torch.inference_mode()
    def push(self, audio: np.ndarray):
        skip = max(0, self.local.stride * SAMPLES - self.samples)
        super().push(audio)
        if len(audio) > skip:
            self.local.push(audio[skip:])

    @torch.inference_mode()
    def predict(self, end_tick: int):
        end = min(end_tick, self.samples // SAMPLES)
        if end <= self.first_window:
            return super().predict(end)
        index = (end - self.first_window - 1) // self.local.stride
        length = end - (index + 1) * self.local.stride
        return self.runtime.predict(self.local.windows()[index][None, :length])

    @torch.inference_mode()
    def align(self, words):
        if self.samples <= self.first_window * SAMPLES or self.runtime.units is None:
            return super().align(words)
        times = [Word(text, float(a), float(b)) for text, a, b in words]
        first = torch.cat(self.segments, dim=1)[0, :self.first_window]
        return self.local.timeline(times, self.runtime.units, prefix=first)
