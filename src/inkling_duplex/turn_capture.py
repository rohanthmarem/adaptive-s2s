from collections.abc import Callable

import numpy as np

from .speech import INPUT_RATE, VAD_FRAME, RecognizedSpeech
from .streaming_asr import StreamingAdapter, StreamingTurn


class TurnCapture:
    def __init__(self, adapter: StreamingAdapter):
        self._adapter = adapter
        self._turn: StreamingTurn | None = None
        self._start: float | None = None
        self._cursor = 0.0
        self.turns: list[dict] = []

    @property
    def counts(self):
        return self._adapter.counts

    def _retire(self):
        if self._turn is not None and self._start is not None:
            self._turn.cancel()
            self.turns.append(
                {"start_sample": int(self._start * INPUT_RATE), **self._turn.metrics()}
            )
            self._turn = None

    def reset(self):
        self._retire()
        self._start = None

    def close(self):
        self.reset()
        self._adapter.close()

    def advance(
        self, start: float, end: float, span: Callable[[float, float], np.ndarray]
    ):
        if start != self._start:
            self.reset()
            self._start = self._cursor = start
            self._turn = self._adapter.begin(int(start * INPUT_RATE))
        if self._turn is None or end == self._cursor:
            return
        first = int(self._cursor * INPUT_RATE)
        n = int(end * INPUT_RATE) - first
        block = span(self._cursor, end)
        if n <= 0 or len(block) != n or not self._turn.push(first, block):
            self._retire()
            return
        self._cursor = end

    def resolve(
        self, start: float, end: float, audio: np.ndarray
    ) -> RecognizedSpeech | None:
        if self._turn is None or start != self._start:
            return None
        first, stop = int(self._cursor * INPUT_RATE), int(end * INPUT_RATE)
        remaining = stop - first
        try:
            if (
                len(audio) != stop - int(start * INPUT_RATE)
                or not 0 <= remaining <= VAD_FRAME + 1
            ):
                return None
            if remaining and not self._turn.push(first, audio[-remaining:]):
                return None
            return self._turn.stop(stop, audio)
        finally:
            self._retire()
