import hashlib
from threading import Lock

import numpy as np

from .shared_ticks import TICK

MAX_SAMPLES = 30 * 16000


def _mono(samples):
    if (
        samples.ndim != 1
        or not len(samples)
        or samples.dtype != np.float32
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Expected finite 16 kHz mono float32 audio")
    return np.ascontiguousarray(samples)


class TurnEncoder:
    def __init__(self, runtime):
        self.runtime = runtime
        self._lock = Lock()
        self._reader = None
        self._active = None
        self._latest = None

    def attach(self, decoder):
        with self._lock:
            if self._reader is not None:
                raise RuntimeError("A recognizer is already attached")
            self._reader = _Clock(self, decoder)
            return self._reader

    def take(self, samples, text):
        with self._lock:
            entry, self._latest = self._latest, None
        pcm = _mono(samples)
        if not TICK <= len(pcm) <= MAX_SAMPLES:
            raise ValueError("Expected a turn between 80 ms and 30 s")
        if entry is not None:
            digest, transcript, stream = entry
            if transcript == text and digest == hashlib.sha256(pcm).digest():
                return stream, "stream"
        stream = self.runtime.stream()
        stream.push(pcm[: len(pcm) // TICK * TICK])
        return stream, "replay"


class _Clock:
    def __init__(self, source, decoder):
        self.source = source
        self.decoder = decoder

    def begin(self):
        source = self.source
        with source._lock:
            if self is not source._reader:
                raise RuntimeError("Recognizer closed")
            source._latest = None
            source._active = marker = object()
        return _Listening(source, marker, self.decoder.begin())

    def close(self):
        with self.source._lock:
            if self.source._reader is not self:
                return
            self.source._active = self.source._latest = self.source._reader = None
        self.decoder.close()


class _Listening:
    def __init__(self, source, marker, turn):
        self.source = source
        self.marker = marker
        self.turn = turn
        self.stream = source.runtime.stream()
        self.tail = np.empty(0, np.float32)
        self.size = 0
        self.digest = hashlib.sha256()

    def push(self, samples):
        pcm = _mono(samples)
        self.turn.push(pcm)
        self.size += len(pcm)
        if self.size > MAX_SAMPLES:
            self.stream = None
            return
        self.digest.update(pcm)
        block = np.concatenate((self.tail, pcm)) if len(self.tail) else pcm
        end = len(block) // TICK * TICK
        if end:
            self.stream.push(block[:end])
        self.tail = block[end:].copy()

    def finish_text(self):
        return self.turn.finish_text()

    def finish(self):
        result = self.turn.finish()
        if result.status == "ok" and self.stream is not None and self.size >= TICK:
            with self.source._lock:
                if self.source._active is self.marker:
                    self.source._active = None
                    self.source._latest = (self.digest.digest(), result.speech.text, self.stream)
        return result

    def cancel(self):
        with self.source._lock:
            if self.source._active is self.marker:
                self.source._active = None
        self.stream = None
        self.turn.cancel()
