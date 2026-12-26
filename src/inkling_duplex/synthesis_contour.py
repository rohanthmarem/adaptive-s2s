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

    def _create_model(self):
        model = super()._create_model()
        model.sess = _PitchSession(model.sess, self._pitch)
        return model

    def synthesize(self, text, voice, cfg=DEFAULT_POLICY, *, is_current=None, style=None):
        token = self._pitch.set(opening_semitones(style))
        try:
            return super().synthesize(text, voice, cfg, is_current=is_current)
        finally:
            self._pitch.reset(token)
