from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from threading import Condition
from time import monotonic

import numpy as np

from adaptive_s2s.tick_alignment import WINDOW

from .speech import INPUT_RATE, VAD_FRAME, RecognizedSpeech

MAX_SAMPLES = WINDOW * INPUT_RATE
DECLINES = {"empty", "invalid", "no_path", "no_ticks", "over_window", "text_only", "unsupported"}


def _pcm(audio):
    return isinstance(audio, np.ndarray) and audio.dtype == np.float32 and audio.ndim == 1 and len(audio) > 0


def _checked(final, text, samples):
    if final.status != "ok":
        return final.status if final.status in DECLINES else "invalid", None
    speech = final.speech
    if (
        not isinstance(speech, RecognizedSpeech)
        or not text
        or speech.text != text
        or text != " ".join(text.split())
        or not speech.words
    ):
        return "invalid", None
    previous = 0.0
    words = []
    for surface, start, end in speech.words:
        if (
            not isinstance(surface, str)
            or not surface.strip()
            or surface.strip() != surface
            or not any(c.isalnum() for c in surface)
            or type(start) not in (int, float)
            or type(end) not in (int, float)
            or not previous <= start < end <= samples / INPUT_RATE
        ):
            return "invalid", None
        words.append((surface, float(start), float(end)))
        previous = end
    if " ".join(w for w, _, _ in words) != text:
        return "invalid", None
    return "ok", RecognizedSpeech(text, tuple(words))


class _ReleaseFailure(RuntimeError):
    pass


class StreamingAdapter:
    def __init__(self, model, *, timeout_s=1.0):
        if not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Expected a positive finite endpoint timeout")
        self._model = model
        self._timeout = timeout_s
        self._changed = Condition()
        self._active = None
        self._closed = False
        self._failure = None
        self._counts = Counter()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-stream-asr")
        self._running = self._shutdown = None

    def begin(self, start_sample: int) -> StreamingTurn:
        if type(start_sample) is not int or start_sample < 0:
            raise ValueError("Expected an absolute 16 kHz sample index")
        with self._changed:
            if self._closed:
                raise RuntimeError("Closed streaming adapter")
            if self._active is not None:
                self._active._retire("superseded")
            self._active = StreamingTurn(self, start_sample)
            return self._active

    @property
    def counts(self):
        with self._changed:
            return dict(self._counts)

    def close(self):
        with self._changed:
            self._closed = True
            if self._active is not None:
                self._active._retire("closed")
            if self._shutdown is None:
                self._shutdown = self._worker.submit(self._model.close)
        try:
            self._shutdown.result(timeout=max(2.0, self._timeout))
        finally:
            self._worker.shutdown(wait=self._shutdown.done())
        if self._failure is not None:
            raise RuntimeError("Streaming backend failed to shut down") from self._failure

    def _wake(self):
        self._changed.notify_all()
        turn = self._active
        if self._running is None and turn is not None and turn._pending():
            self._running = turn
            self._worker.submit(turn._decode, self._model).add_done_callback(self._finished)

    def _finished(self, future):
        with self._changed:
            turn, self._running = self._running, None
            error = future.exception()
            if error is not None:
                turn._error = type(error).__name__
            if isinstance(error, _ReleaseFailure):
                self._failure = error
                self._closed = True
                if self._active is not None:
                    self._active._retire("backend_failed")
            elif error is not None:
                turn._retire("decoder_error")
            elif self._active is turn:
                reason, turn._speech = future.result()
                if turn._speech is None:
                    turn._retire(reason)
            self._wake()


class StreamingTurn:
    def __init__(self, owner, start):
        self._owner = owner
        self._changed = owner._changed
        self._start = start
        self._audio = np.empty(MAX_SAMPLES, np.float32)
        self._received = self._consumed = self._peak = 0
        self._status = "open"
        self._error = None
        self._speech = None
        self._times = dict.fromkeys(("begin", "push", "slowest_push", "flush", "align", "stop"), 0.0)

    def metrics(self):
        with self._changed:
            return {
                "status": self._status,
                "error": self._error,
                "draining": self._owner._running is self and self._owner._active is not self,
                "received": self._received,
                "consumed": self._consumed,
                "peak_pending_samples": self._peak,
                "seconds": self._times.copy(),
            }

    def _retire(self, reason):
        if self._owner._active is self:
            self._owner._active = None
            self._owner._counts[reason] += 1
            self._status = reason
            self._audio = self._speech = None
            self._changed.notify_all()

    def cancel(self):
        with self._changed:
            self._retire("cancelled")

    def push(self, first_sample: int, audio16: np.ndarray) -> bool:
        with self._changed:
            if self._owner._active is not self:
                return False
            if self._status != "open":
                self._retire("resumed")
            elif type(first_sample) is not int or first_sample != self._start + self._received:
                self._retire("discontinuous")
            elif not _pcm(audio16):
                self._retire("bad_audio")
            elif self._received + len(audio16) > MAX_SAMPLES:
                self._retire("over_window")
            else:
                dest = self._audio[self._received : self._received + len(audio16)]
                dest[:] = audio16
                if not np.isfinite(dest).all():
                    self._retire("bad_audio")
                    return False
                self._received += len(audio16)
                self._peak = max(self._peak, self._received - self._consumed)
                self._owner._wake()
                return True
            return False

    def stop(self, end_sample: int, exact_audio16: np.ndarray) -> RecognizedSpeech | None:
        started = monotonic()
        deadline = started + self._owner._timeout
        with self._changed:
            if self._owner._active is not self or self._status != "open":
                return None
            try:
                if type(end_sample) is not int or end_sample != self._start + self._received:
                    self._retire("mismatch")
                    return None
                return self._finish(exact_audio16, deadline)
            finally:
                self._times["stop"] = monotonic() - started

    def _finish(self, audio, deadline):
        if not _pcm(audio) or not np.array_equal(self._audio[: self._received], audio):
            self._retire("mismatch")
            return None
        self._status = "stopping"
        self._owner._wake()
        self._changed.wait_for(
            lambda: self._owner._active is not self or self._speech is not None,
            timeout=deadline - monotonic(),
        )
        if self._owner._active is not self:
            return None
        if self._speech is None or monotonic() > deadline:
            self._retire("timeout")
            return None
        if not np.array_equal(self._audio[: self._received], audio):
            self._retire("mismatch")
            return None
        result = self._speech
        self._retire("ok")
        return result

    def _pending(self):
        return self._speech is None and (
            self._status == "stopping" or self._received - self._consumed >= VAD_FRAME
        )

    def _timed(self, name, method, *args):
        started = monotonic()
        try:
            return method(*args)
        finally:
            elapsed = monotonic() - started
            with self._changed:
                self._times[name] += elapsed
                if name == "push":
                    self._times["slowest_push"] = max(self._times["slowest_push"], elapsed)

    def _decode(self, model):
        with self._changed:
            if self._owner._active is not self:
                return "cancelled", None
        stream = self._timed("begin", model.begin)
        try:
            return self._consume(stream)
        finally:
            try:
                stream.cancel()
            except Exception as exc:
                raise _ReleaseFailure("Streaming decoder could not release its turn") from exc

    def _consume(self, stream):
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._owner._active is not self or self._pending())
                if self._owner._active is not self:
                    return "cancelled", None
                if self._received == self._consumed:
                    break
                stop = min(self._received, self._consumed + VAD_FRAME)
                block = self._audio[self._consumed : stop]
            self._timed("push", stream.push, block)
            with self._changed:
                self._consumed = stop
        text = self._timed("flush", stream.finish_text)
        with self._changed:
            if self._owner._active is not self:
                return "cancelled", None
        final = self._timed("align", stream.finish)
        return _checked(final, text, self._received)
