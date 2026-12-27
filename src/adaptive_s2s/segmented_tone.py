import numpy as np
import torch

from .affect_runtime import AffectRuntime, AffectStream
from .causal_prosody import extract_causal_frames
from .delivery_model import SAMPLES


class SegmentedToneStream(AffectStream):
    segment_ticks = 48

    def __init__(self, runtime: AffectRuntime):
        super().__init__(runtime)
        self.tone_state = None
        self.tone_segments = []

    def _add_tone(self, frames, full):
        tick = self.samples // SAMPLES
        start = min(full.size(1), max(0, self.segment_ticks - tick))
        if start:
            self.tone_segments.append(full[:, :start])
        while start < full.size(1):
            offset = (tick + start) % self.segment_ticks
            end = min(start + self.segment_ticks - offset, full.size(1))
            hidden, state = self.runtime.model.encode(
                frames[:, 4 * start : 4 * end], self.tone_state if offset else None
            )
            self.tone_state = state if (tick + end) % self.segment_ticks else None
            self.tone_segments.append(hidden)
            start = end

    @torch.inference_mode()
    def push(self, audio: np.ndarray):
        if (
            audio.ndim != 1
            or not len(audio)
            or len(audio) % SAMPLES
            or not np.isfinite(audio).all()
        ):
            raise ValueError("Push complete finite mono ticks")
        frames, aux, self.acoustic = extract_causal_frames(audio, self.acoustic)
        x = torch.from_numpy(frames)[None]
        if self.runtime.stem is not None:
            wave = torch.as_tensor(audio, dtype=torch.float32)[None]
            stem, self.waveform_tail = self.runtime.stem(wave, self.waveform_tail)
            x = torch.cat((x, stem), dim=2)
        hidden, self.state = self.runtime.model.encode(x, self.state)
        self._add_tone(x, hidden)
        self.segments.append(hidden)
        self.voicing.append(aux["f0"] > 0)
        self.confidence.append(aux["evidence"])
        self.audio.append(audio.copy())
        self.samples += len(audio)

    @torch.inference_mode()
    def predict(self, end_tick: int):
        if not self.tone_segments or end_tick < 1:
            return None
        return self.runtime.predict(torch.cat(self.tone_segments, dim=1)[:, :end_tick])


class RecentToneStream(AffectStream):
    window_ticks = 16

    @torch.inference_mode()
    def predict(self, end_tick: int):
        stop = self.samples // SAMPLES
        end = min(end_tick, stop)
        if end < 1:
            return None
        start = max(0, end - self.window_ticks)
        pieces = []
        for block in reversed(self.segments):
            first = stop - block.size(1)
            if first < end:
                pieces.append(block[:, max(0, start - first) : end - first])
            if first <= start:
                break
            stop = first
        return self.runtime.predict(torch.cat(pieces[::-1], dim=1))
