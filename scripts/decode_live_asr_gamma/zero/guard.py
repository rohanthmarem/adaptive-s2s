from __future__ import annotations

import math


def all_zero(audio):
    try:
        view = memoryview(audio)
    except TypeError:
        return False
    if not (
        view.ndim == 1 and view.format == "f" and view.itemsize == 4 and view.nbytes
        and view.c_contiguous
    ):
        return False
    words = view.cast("B").cast("I")
    return not any(word & 0x7FFFFFFF for word in words)


def exact_silence(start, end, audio):
    return (
        math.isfinite(start) and math.isfinite(end) and 0 <= start < end
        and all_zero(audio) and int(end * 16000) - int(start * 16000) == len(audio)
    )


class ExactZeroASR:
    def __init__(self, shared, empty):
        self.shared = shared
        self.empty = empty
        self.rejected = self.blocked = self.detached = self.cancelled = self.retired = 0

    def prefetch(self, start_s, end_s, audio16):
        if exact_silence(start_s, end_s, audio16):
            self.rejected += 1
            return False
        return self.shared.prefetch(start_s, end_s, audio16)

    def recognize(self, start_s, end_s, audio16):
        result = self.recognition(start_s, end_s, audio16)
        return result.text, list(result.words)

    def recognition(self, start_s, end_s, audio16, *, capture=None):
        if not exact_silence(start_s, end_s, audio16):
            return self.shared.recognition(start_s, end_s, audio16, capture=capture)
        with self.shared._lock:
            self.blocked += 1
            if self.shared._pending is not None:
                _, _, future = self.shared._pending
                self.shared._pending = None
                self.detached += 1
                self.cancelled += int(future.cancel())
            self.shared._key = self.shared._audio = self.shared._recognized = None
            if capture is not None and capture._start == start_s and capture._cursor <= end_s:
                capture.reset()
                self.retired += 1
            return self.empty

    def close(self):
        self.shared.close()
