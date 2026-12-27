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

    @property
    def counts(self):
        return self._adapter.counts

    def reset(self):
        if self._turn is not None:
            self._turn.cancel()
            self._turn = None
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
            self._turn.cancel()
            self._turn = None
            return
        self._cursor = end

    def resolve(
        self, start: float, end: float, audio: np.ndarray
    ) -> RecognizedSpeech | None:
        if self._turn is None or start != self._start:
            return None
        turn, self._turn = self._turn, None
        first, stop = int(self._cursor * INPUT_RATE), int(end * INPUT_RATE)
        remaining = stop - first
        if (
            len(audio) != stop - int(start * INPUT_RATE)
            or not 0 <= remaining <= VAD_FRAME + 1
        ):
            turn.cancel()
            return None
        if remaining and not turn.push(first, audio[-remaining:]):
            turn.cancel()
            return None
        return turn.stop(stop, audio)
