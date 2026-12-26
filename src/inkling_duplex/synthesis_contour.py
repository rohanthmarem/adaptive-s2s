import os
from contextvars import ContextVar

import numpy as np
import soxr

from adaptive_s2s.config import DEFAULT_POLICY
from adaptive_s2s.tts import SAMPLE_RATE, KokoroTTS

PITCH_INPUT = "opening_semitones"
MIN_PHONEMES = 10
FULL_PHONEMES = 20
PEAK_LIMIT = 0.98
PEAK_OVERSAMPLE = 8
OUTPUT_OVERSAMPLE = 16
OUTPUT_TRIGGER = 0.99


def _enabled(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def protect_output(audio: np.ndarray) -> np.ndarray:
    if not audio.size:
        return audio
    stream = soxr.ResampleStream(SAMPLE_RATE, SAMPLE_RATE * OUTPUT_OVERSAMPLE, 1, dtype=audio.dtype)
    peak = 0.0
    for start in range(0, len(audio), SAMPLE_RATE):
        stop = start + SAMPLE_RATE
        window = audio[start:stop]
        if not np.isfinite(window).all():
            raise ValueError("Expected finite Kokoro output")
        interpolated = stream.resample_chunk(window, last=stop >= len(audio))
        peak = max(peak, np.abs(window).max(), np.abs(interpolated).max(initial=0))
    return audio * (PEAK_LIMIT / peak) if peak > OUTPUT_TRIGGER else audio


def opening_semitones(style) -> float:
    if getattr(style, "evidence", None) != "good":
        return 0.0
    instruction = getattr(style, "instruct", None)
    clarify = getattr(style, "clarify_hint", None)
    if instruction == "gentle, unhurried, reassuring" and clarify is True:
        return -1.0
    if instruction == "steady, concise, direct" and clarify is False:
        return 1.0
    return 0.0


class _PitchSession:
    def __init__(self, session, pitch):
        inputs = {item.name: item for item in session.get_inputs()}
        control = inputs.get(PITCH_INPUT)
        if control is None or control.type != "tensor(float)" or control.shape != [1]:
            raise RuntimeError("Expected a Kokoro graph built by build_synthesis_contour.py")
        self.session = session
        self.pitch = pitch

    def __getattr__(self, name):
        return getattr(self.session, name)

    def run(self, output_names, input_feed, run_options=None):
        steps = self.pitch.get()
        if steps:
            phonemes = input_feed["tokens"].shape[-1] - 2
            support = (phonemes - MIN_PHONEMES) / (FULL_PHONEMES - MIN_PHONEMES)
            steps *= min(1.0, max(0.0, support))
        extra = np.array([steps], dtype=np.float32)
        outputs = self.session.run(output_names, {**input_feed, PITCH_INPUT: extra}, run_options)
        if steps and outputs[0].size:
            audio = outputs[0]
            interpolated = soxr.resample(audio.ravel(), SAMPLE_RATE, SAMPLE_RATE * PEAK_OVERSAMPLE)
            peak = max(np.abs(audio).max(), np.abs(interpolated).max())
            if peak > PEAK_LIMIT:
                audio *= PEAK_LIMIT / peak
        return outputs


class ContourKokoroTTS(KokoroTTS):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._pitch = ContextVar(PITCH_INPUT, default=0.0)
        self._pitch_enabled = _enabled("INKLING_KOKORO_PITCH", True)
        self._safe_level = _enabled("INKLING_KOKORO_SAFE_LEVEL", False)

    def _create_model(self):
        model = super()._create_model()
        model.sess = _PitchSession(model.sess, self._pitch)
        return model

    def synthesize(self, text, voice, cfg=DEFAULT_POLICY, *, is_current=None, style=None):
        run = self._run
        token = self._pitch.set(opening_semitones(style) if self._pitch_enabled else 0.0)
        try:
            audio, rate = super().synthesize(text, voice, cfg, is_current=is_current)
        finally:
            self._pitch.reset(token)
        if self._safe_level and audio.size:
            audio = protect_output(audio)
            if run.terminate or (is_current is not None and not is_current()):
                return np.empty(0, dtype=np.float32), rate
        return audio, rate
