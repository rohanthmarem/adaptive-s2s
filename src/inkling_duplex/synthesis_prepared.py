from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import copy_context
from threading import Event, Lock, get_native_id

import numpy as np

from .speech import KokoroOnnxVoice, _speech_current
from .synthesis_worker import WarmedSynthesis, warmed_synthesis


class PreparedVoice:
    def __init__(self, voice: KokoroOnnxVoice, worker: WarmedSynthesis):
        self._voice = voice
        self._worker = worker
        self._lock = Lock()
        self._epoch: Event | None = Event()

    def _active(self) -> Event:
        if self._epoch is None:
            raise RuntimeError("Prepared voice is closed")
        return self._epoch

    def warm(self) -> None:
        with self._lock:
            self._active()

    def cancel(self) -> None:
        self._invalidate(close=False)

    def _invalidate(self, *, close: bool) -> None:
        with self._lock:
            if self._epoch is not None:
                self._epoch.set()
                self._epoch = None if close else Event()
                self._voice.cancel()

    def synthesize(self, text: str, style=None) -> np.ndarray:
        if get_native_id() == self._worker.thread_id:
            raise RuntimeError("Recursive synthesis on the prepared worker")
        with self._lock:
            epoch = self._active()
            task = self._worker.pool.submit(copy_context().run, self._render, epoch, text, style)
        try:
            samples = task.result()
            return np.empty(0, dtype=np.float32) if epoch.is_set() else samples
        except CancelledError:
            if not epoch.is_set():
                raise
            return np.empty(0, dtype=np.float32)

    def _render(self, epoch: Event, text: str, style) -> np.ndarray:
        parent = _speech_current.get()

        def current():
            return not epoch.is_set() and (parent is None or parent())

        if not current():
            return np.empty(0, dtype=np.float32)
        token = _speech_current.set(current)
        try:
            samples = self._voice.synthesize(text, style=style)
            return samples if current() else np.empty(0, dtype=np.float32)
        finally:
            _speech_current.reset(token)


@contextmanager
def prepared_voice(voice: KokoroOnnxVoice) -> Iterator[PreparedVoice]:
    with warmed_synthesis(voice) as worker:
        prepared = PreparedVoice(voice, worker)
        try:
            yield prepared
        finally:
            prepared._invalidate(close=True)
