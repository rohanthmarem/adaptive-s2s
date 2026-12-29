from __future__ import annotations

from collections import deque
from concurrent.futures import CancelledError, Future
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from queue import Full
from threading import Condition, Event, Thread, current_thread

import numpy as np

from .phrase_delivery import _copy_pcm
from .speech import _speech_current


@dataclass(slots=True)
class _Request:
    text: str | None
    style: object
    revoked: Event
    context: Context = field(default_factory=copy_context)
    completion: Future = field(default_factory=Future)

    def current(self, parent):
        if self.revoked.is_set():
            return False
        return parent is None or (parent() and not self.revoked.is_set())


class VoiceWorker:
    def __init__(self, voice, *, capacity: int = 1):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Expected a positive number of waiting requests")
        if getattr(voice, "_ready", False) is True:
            raise ValueError("Give the worker a fresh voice before warmup")
        self._voice = voice
        self._capacity = capacity
        self._changed = Condition()
        self._pending: deque[_Request] = deque()
        self._active: _Request | None = None
        self._revoked = Event()
        self._interrupting: Thread | None = None
        self._warmed = self._closed = False
        self._thread = Thread(target=self._serve, name="inkling-voice-owner")
        self._thread.start()

    def __enter__(self):
        with self._changed:
            if self._closed:
                raise RuntimeError("Voice worker is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def warm(self) -> None:
        self._call(None, None)

    def synthesize(self, text: str, style=None) -> np.ndarray:
        if not isinstance(text, str):
            raise TypeError("Expected voice text")
        return self._call(text, style)

    def _call(self, text, style):
        with self._changed:
            if current_thread() in (self._thread, self._interrupting):
                raise RuntimeError("Recursive voice request")
            if self._closed:
                raise RuntimeError("Voice worker is closed")
            if len(self._pending) >= self._capacity:
                raise Full("Voice worker queue is full")
            request = _Request(text, style, self._revoked)
            self._pending.append(request)
            self._changed.notify_all()
        result = request.completion.result()
        if not request.current(_speech_current.get()):
            if text is None:
                raise CancelledError("Warmup cancelled")
            return np.empty(0, np.float32)
        return result

    def _render(self, request):
        parent = _speech_current.get()

        def current():
            return request.current(parent)

        if not current():
            if request.text is None:
                raise CancelledError("Warmup cancelled")
            return np.empty(0, np.float32)
        token = _speech_current.set(current)
        try:
            if request.text is None:
                if not self._warmed:
                    self._voice.warm()
                    if not current():
                        raise CancelledError("Warmup cancelled")
                    if getattr(self._voice, "_ready", True) is False:
                        raise RuntimeError("Voice warmup did not produce audio")
                    self._warmed = True
                return None
            if request.style is None:
                samples = self._voice.synthesize(request.text)
            else:
                samples = self._voice.synthesize(request.text, style=request.style)
            if not current():
                return np.empty(0, np.float32)
            if isinstance(samples, np.ndarray) and samples.shape == (0,) and samples.dtype == np.float32:
                return np.empty(0, np.float32)
            return _copy_pcm(samples)
        finally:
            _speech_current.reset(token)

    def _take(self):
        with self._changed:
            self._changed.wait_for(
                lambda: self._interrupting is None and (self._closed or self._pending)
            )
            if self._closed:
                return None
            self._active = self._pending.popleft()
            return self._active

    def _serve(self):
        while (request := self._take()) is not None:
            try:
                samples = request.context.run(self._render, request)
            except BaseException as exc:
                with self._changed:
                    self._active = None
                    request.completion.set_exception(exc)
            else:
                with self._changed:
                    self._active = None
                    request.completion.set_result(samples)
                del samples
            finally:
                del request

    def _revoke(self, *, close):
        with self._changed:
            if self._closed:
                return
            self._closed = close
            self._revoked.set()
            interrupt = self._active is not None and self._active.revoked is self._revoked
            if interrupt:
                self._interrupting = current_thread()
            self._revoked = Event()
            while self._pending:
                self._pending.popleft().completion.set_result(None)
            self._changed.notify_all()
        if interrupt:
            try:
                self._voice.cancel()
            finally:
                with self._changed:
                    self._interrupting = None
                    self._changed.notify_all()

    def cancel(self) -> None:
        self._revoke(close=False)

    def close(self) -> None:
        with self._changed:
            if current_thread() in (self._thread, self._interrupting):
                raise RuntimeError("Cannot join the voice worker from a callback")
        try:
            self._revoke(close=True)
        finally:
            self._thread.join()
            self._voice = None
