import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class EndpointAudio:
    samples: np.ndarray
    text: str
    previous: str | None

    @classmethod
    def capture(cls, audio, text, prior):
        if (
            audio.ndim != 1
            or audio.dtype != np.float32
            or not audio.size
            or not np.isfinite(audio).all()
        ):
            raise ValueError("Expected a finite float32 mono turn")
        previous = None
        if prior and prior[-1].role == "assistant":
            previous = prior[-1].text.strip().removesuffix("—").strip() or None
        return cls(np.frombuffer(audio.tobytes(), dtype=np.float32), text, previous)

    def deliver(self, reply, current, submit):
        if not current():
            return
        start = time.perf_counter()
        phrase = reply(self, current)
        if phrase is None or not current():
            return
        if not isinstance(phrase, str) or not phrase.strip():
            raise ValueError("Expected a complete spoken reply or abstention")
        submit(phrase, time.perf_counter() - start)


class AudioReply(Protocol):
    def __call__(self, turn: EndpointAudio, current: Callable[[], bool], /) -> str | None: ...


def validate_audio_reply(parts, settings):
    if parts.llm is not None or not callable(parts.audio_reply):
        raise ValueError("Choose exactly one decoder for the call")
    if (
        parts.prosody is not None
        or settings.use_prosody
        or settings.use_reasoning
        or settings.use_grounding
        or settings.planner
        or settings.check
        or settings.reply_policy != "raw"
        or settings.join_unspoken
        or settings.preview_speech
    ):
        raise ValueError("Endpoint audio replies own the prompt and emit complete replies")
