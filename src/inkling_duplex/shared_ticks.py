import hashlib
from threading import Lock

import numpy as np

TICK = 1280


def _identity(parts, samples, text):
    digest = hashlib.sha256()
    size = 0
    for part in parts:
        if part.ndim != 1 or part.dtype != np.float32:
            raise ValueError("Expected mono float32 samples")
        size += len(part)
        digest.update(np.ascontiguousarray(part))
    if samples != size:
        raise ValueError("Alignment audio does not cover the recognized span")
    return digest.digest(), text


class SharedTicks:
    def __init__(self, *, reuse=True):
        self.reuse = reuse
        self._lock = Lock()
        self._runtime = None
        self._reader = None
        self._latest = None

    def attach(self, decoder):
        with self._lock:
            if self._reader is not None or decoder.runtime is None:
                raise RuntimeError("Expected an idle reader and an alignment encoder")
            self._runtime = decoder.runtime
            self._reader = _Reader(decoder, self)
            return self._reader

    def _save(self, reader, entry):
        with self._lock:
            if reader is self._reader:
                self._latest = entry

    def _detach(self, reader):
        with self._lock:
            if reader is self._reader:
                self._latest = self._reader = self._runtime = None

    def read(self, wave, text):
        if (
            len(wave) < TICK
            or wave.ndim != 1
            or wave.dtype != np.float32
            or not np.isfinite(wave).all()
        ):
            raise ValueError("Expected at least one complete tick of finite float32 samples")
        with self._lock:
            runtime = self._runtime
            if runtime is None:
                raise RuntimeError("Speech encoder is not attached")
            if self._latest is not None and self._latest[0] == _identity([wave], len(wave), text):
                _, ticks = self._latest
                self._latest = None
                return ticks, "shared"
        stream = runtime.stream()
        for i in range(0, len(wave) - TICK + 1, TICK):
            stream.push(wave[i : i + TICK])
        return stream.bridge_ticks(), "fallback" if self.reuse else "replay"


class _Reader:
    def __init__(self, decoder, source):
        self.decoder = decoder
        self.source = source

    def begin(self):
        turn = self.decoder.begin()
        self.source._save(self, None)
        return _Turn(self, turn) if self.source.reuse else turn

    def close(self):
        try:
            self.decoder.close()
        finally:
            self.source._detach(self)


class _Turn:
    def __init__(self, reader, turn):
        self.reader = reader
        self.turn = turn

    def push(self, samples):
        return self.turn.push(samples)

    def finish_text(self):
        return self.turn.finish_text()

    def cancel(self):
        return self.turn.cancel()

    def finish(self):
        stream, tail, n = self.turn.features, self.turn.tail, self.turn.samples
        result = self.turn.finish()
        if result.status == "ok" and stream is not None and n >= TICK:
            if len(tail) != n % TICK:
                raise ValueError("Incorrect alignment tail")
            key = _identity([*stream.audio, tail], n, result.speech.text)
            ticks = stream.bridge_ticks()
            if any(
                len(values) != n // TICK for values in (ticks.hidden, ticks.energy, ticks.quality)
            ):
                raise ValueError("Incomplete alignment representation")
            self.reader.source._save(self.reader, (key, ticks))
        return result
