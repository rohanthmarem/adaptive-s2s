from __future__ import annotations

import hashlib

from scripts import decode_d18_shadow_contract as contract
from scripts.decode_d18_pilot_guard import require

TICK = 1280
FRAME = 512


def pcm_digest(audio):
    return hashlib.sha256(memoryview(audio).cast("B")).hexdigest()


def capture(session, turn, start, stop, last_voice, audio):
    length = len(audio)
    ticks, leftover = divmod(length, TICK)
    return contract.Capture(
        session, turn, 0, pcm_digest(audio), 0, start, last_voice, stop, length, length, length,
        ticks, leftover, (ticks + 3) // 4, 772, (stop - last_voice) // FRAME, 16000, FRAME, TICK,
    )


class Listening:
    def __init__(self, target, trace):
        self.target, self.trace = target, trace
        self.native = target.turn.decoder._stream
        self.update = self.native.update_transcription
        self.restore = "update_transcription" in vars(self.native)
        self.stopping = False
        self.native.update_transcription = self.observe

    def observe(self, *args, **kwargs):
        result = self.update(*args, **kwargs)
        lines = tuple(line.text or "" for line in result.lines)
        self.trace.update(self.target.turn.samples, lines, self.stopping)
        return result

    def push(self, samples):
        self.target.push(samples)

    def finish_text(self):
        self.trace.seal(self.target)
        self.stopping = True
        self.trace.flush_ms = self.trace.now()
        return self.target.finish_text()

    def finish(self):
        return self.target.finish()

    def cancel(self):
        try:
            self.target.cancel()
        finally:
            if self.restore:
                self.native.update_transcription = self.update
            else:
                del self.native.update_transcription


class Clock:
    def __init__(self, source):
        self.source = source
        self.current = None

    def begin(self):
        require(self.current is not None, "capture_unbound")
        return self.current.listen(self.source.begin())

    def close(self):
        self.source.close()


class Trace:
    def __init__(self, session, turn, start, tap, project, pool, now):
        self.session, self.turn, self.start = session, turn, start
        self.project, self.pool, self.now = project, pool, now
        self.observer = None
        if tap:
            from scripts.decode_d18_shadow import Observer

            self.observer = Observer()
        self.handle = self.wave = self.future = self.due = None
        self.trigger_ms = self.flush_ms = self.ready_ms = None
        self.stop = self.last_voice = None
        self.updates = []
        self.listening = False

    def listen(self, target):
        require(not self.listening, "duplicate_begin")
        self.listening = True
        return Listening(target, self)

    def update(self, samples, lines, stopping):
        self.updates.append((samples, stopping, contract.digest(contract.joined(lines))))
        if self.observer is not None:
            self.observer.partial(samples, lines, stopping=stopping)

    def update_counts(self):
        final = sum(stopping for _, stopping, _ in self.updates)
        return [len(self.updates) - final, final]

    def endpoint(self, handle, wave, stop, last_voice, due):
        require(self.wave is None and len(wave) == stop - self.start, "endpoint")
        self.handle, self.wave, self.stop, self.last_voice, self.due = handle, wave, stop, last_voice, due

    def snapshot(self):
        return capture(self.session, self.turn, self.start, self.stop, self.last_voice, self.wave)

    def request(self, text):
        return contract.Request(self.snapshot(), text)

    def seal(self, listening):
        if self.observer is None:
            return
        require(self.trigger_ms is None, "duplicate_flush")
        self.trigger_ms = self.now()
        metrics = self.handle.metrics()
        with self.handle._changed:
            if self.handle._owner._active is not self.handle or self.handle._start != self.start:
                return
        with listening.source._lock:
            if listening.source._active is not listening.marker:
                return
        if (
            metrics["status"] != "stopping" or metrics["received"] != metrics["consumed"]
            or metrics["received"] != listening.size or listening.size != len(self.wave)
            or listening.stream is None
        ):
            return
        wave = self.snapshot()
        if (
            listening.digest.hexdigest() != wave.pcm_sha256 or listening.stream.samples != wave.full_ticks * TICK
            or len(listening.tail) != wave.ignored_tail
            or pcm_digest(listening.tail) != pcm_digest(self.wave[wave.full_ticks * TICK:])
        ):
            return
        request = self.observer.freeze(wave, self.trigger_ms)
        if request is not None:
            self.future = self.pool.submit(self.compute, request, listening.stream)

    def compute(self, request, stream):
        projection = self.project(request, self.wave, stream)
        return projection, self.now()

    def revoke(self):
        if self.observer is not None:
            self.observer.revoke()

    def settle(self, reference, returned_ms, *, fallback):
        if self.observer is None:
            return contract.Credit("no_observer")
        if self.future is not None:
            result, self.ready_ms = self.future.result(timeout=2)
            if result is None:
                self.observer.clear()
                self.observer.closed = True
                return contract.Credit("abstain")
            self.observer.complete(result, self.ready_ms)
        arm = contract.Arm(self.due, returned_ms, fallback=fallback)
        return self.observer.compare(contract.Pair(arm, arm, self.flush_ms), reference)
