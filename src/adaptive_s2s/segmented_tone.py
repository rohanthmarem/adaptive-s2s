from copy import deepcopy

import numpy as np
import torch

from .affect_runtime import AffectRuntime, AffectStream
from .delivery_model import SAMPLES


class SegmentedToneStream(AffectStream):
    segment_ticks = 48

    def __init__(self, runtime: AffectRuntime):
        super().__init__(runtime)
        self.tone: AffectStream | None = None

    @torch.inference_mode()
    def push(self, audio: np.ndarray):
        if (
            not len(audio)
            or len(audio) % SAMPLES
            or audio.ndim != 1
            or not np.isfinite(audio).all()
        ):
            raise ValueError("Push complete finite mono ticks")
        width = self.segment_ticks * SAMPLES
        remaining = max(0, width - self.samples)
        if remaining:
            super().push(audio[:remaining])
            audio = audio[remaining:]
        if not len(audio):
            return
        if self.tone is None:
            self.tone = AffectStream(self.runtime)
            self.tone.acoustic = deepcopy(self.acoustic)
            self.tone.waveform_tail = self.waveform_tail
            self.tone.segments = self.segments.copy()
        super().push(audio)
        while len(audio):
            offset = self.tone.samples % width
            if offset == 0:
                self.tone.state = None
            block = audio[: width - offset]
            self.tone.push(block)
            audio = audio[len(block) :]

    def predict(self, end_tick: int):
        if self.tone is None or end_tick <= self.segment_ticks:
            return super().predict(end_tick)
        return self.tone.predict(end_tick)
