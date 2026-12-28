from __future__ import annotations

import math
from contextlib import contextmanager
from typing import ClassVar

import numpy as np

from inkling_duplex.speech import INPUT_RATE, WhisperWordRecognizer, recognize_speech

FALLBACKS = ("whisper", "bounded", "moonshine", "single")


class Bounded:
    search: ClassVar[dict[str, int]] = {"beam_size": 1}

    def __init__(self, model):
        self.model = model

    def transcribe(self, audio):
        if audio.ndim != 1 or audio.dtype != np.float32 or not np.isfinite(audio).all():
            raise ValueError("Expected finite mono float32 samples")
        if len(audio) < INPUT_RATE // 10:
            return ""
        parts, _ = self.model.transcribe(
            audio,
            **self.search,
            temperature=0.0,
            language="en",
            word_timestamps=False,
            without_timestamps=True,
            condition_on_previous_text=False,
            max_new_tokens=min(440, 8 + math.ceil(12 * len(audio) / INPUT_RATE)),
        )
        return " ".join(v.text.strip() for v in parts if v.text.strip())


class SinglePass(Bounded):
    search: ClassVar[dict[str, int]] = {"beam_size": 5, "no_repeat_ngram_size": 3}


def recognizer(mode):
    if mode == "whisper":
        return WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    if mode == "single":
        from faster_whisper import WhisperModel
        from faster_whisper.utils import _MODELS

        from adaptive_s2s.asr import cached_model_path

        return SinglePass(
            WhisperModel(
                cached_model_path(_MODELS["base.en"]),
                device="cpu",
                compute_type="int8",
                local_files_only=True,
            )
        )
    if mode == "bounded":
        from scripts.decode_live_asr_models import compact_recognizer

        compact = compact_recognizer()
        return Bounded(compact.asr._model)
    if mode == "moonshine":
        from scripts.decode_live_asr_models import Moonshine

        return Moonshine(
            False, {"ort_providers": "CPU", "word_timestamps": False, "vad_threshold": 0.0}
        )
    raise ValueError("Unknown speech recognizer")


@contextmanager
def warmed(mode):
    model = recognizer(mode)
    try:
        silence = np.zeros(INPUT_RATE, np.float32)
        if mode == "whisper":
            model.words(silence)
        else:
            recognize_speech(model, silence)
        yield model
    finally:
        if close := getattr(model, "close", None):
            close()
