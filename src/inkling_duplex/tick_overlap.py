from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, wait
from contextlib import AbstractContextManager
from dataclasses import dataclass
from threading import RLock, current_thread, local
from time import perf_counter

from .tone_reply import ToneReplies
from .turn_encoder import TICK, TurnEncoder


@dataclass(slots=True, eq=False)
class _Endpoint:
    generation: object
    stream: object = None
    future: Future | None = None
    accepted: bool = False
    tail: bytes = b""
    submitted: float = 0
    started: float = 0
    finished: float = 0
    resolved: float = 0
    bypass: str = "unarmed"

    def timing(self, status):
        duration = self.finished - self.started
        overlap = max(0, min(self.finished, self.resolved) - self.started)
        return {
            "status": status,
            "tail_samples": len(self.tail) // 4,
            "queue_s": self.started - self.submitted,
            "finish_s": duration,
            "asr_overlap_s": overlap,
            "after_asr_s": duration - overlap,
        }


class _Scores:
    def __init__(self, endpoint, scores):
        self._tail = endpoint.tail
        self._scores = scores

    def finish(self, tail):
        scores, self._scores = self._scores, None
        if scores is None or tail.tobytes() != self._tail:
            raise ValueError("Expected one exact residual")
        return scores


class _Flush:
    def __init__(self, source, endpoint, listening):
        self._source = source
        self._endpoint = endpoint
        self._listening = listening
        self.push = listening.push
        self.finish = listening.finish
        self.cancel = listening.cancel

    def finish_text(self):
        self._source.arm(self._endpoint, self._listening)
        return self._listening.finish_text()


class _Clock:
    def __init__(self, source, clock):
        self._source = source
        self._clock = clock

    def begin(self):
        epoch = self._source.current()
        return _Flush(self._source, epoch, self._clock.begin())

    def close(self):
        self._source.invalidate()
        self._clock.close()


class _Decision:
    def __init__(self, source, endpoint, turn):
        self._source = source
        self._endpoint = endpoint
        self._turn = turn
        self.push = turn.push
        self.metrics = turn.metrics

    def stop(self, end_sample, exact_audio16):
        result = None
        try:
            result = self._turn.stop(end_sample, exact_audio16)
            return result
        finally:
            self._source.resolve(self._endpoint, result is not None)

    def cancel(self):
        self._source.resolve(self._endpoint, False)
        self._turn.cancel()


class _CheckedAdapter:
    def __init__(self, source, adapter):
        self._source = source
        self._adapter = adapter

    @property
    def counts(self):
        return self._adapter.counts

    def begin(self, start_sample):
        turn = self._adapter.begin(start_sample)
        try:
            return _Decision(self._source, self._source.begin(), turn)
        except BaseException:
            turn.cancel()
            raise

    def close(self):
        self._source.invalidate()
        self._adapter.close()


class _Source:
    def __init__(self, agent):
        self._agent = agent
        self._base = TurnEncoder(agent.source.runtime)
        self._lock = RLock()
        self._request = local()
        self._counts = Counter()
        self._current = self._pending = self._owner = None
        self._closed = False
        self._replies = 0
        self.last = None

    def attach(self, decoder):
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed listener")
            return _Clock(self, self._base.attach(decoder))

    def checked(self, adapter):
        return _CheckedAdapter(self, adapter)

    @property
    def counts(self):
        with self._lock:
            return dict(self._counts)

    def current(self):
        with self._lock:
            return self._current

    def begin(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed listener")
            if self._current is not None:
                self._counts["superseded"] += 1
            self._current = _Endpoint(self._agent._generation)
            return self._current

    def resolve(self, endpoint, accepted):
        with self._lock:
            if self._current is not endpoint or endpoint.accepted:
                return
            if accepted:
                endpoint.accepted = True
                endpoint.resolved = perf_counter()
            else:
                self._counts["declined"] += 1
                self._current = None

    def invalidate(self, *, keep_listening=False):
        with self._lock:
            if keep_listening and self._current is not None and self._current.stream is None:
                return
            self._current = None

    def close(self):
        with self._lock:
            self._closed = True
            self._current = None
            pending = self._pending
            owner = self._owner
        if pending is not None and not pending.cancel() and owner is not current_thread():
            wait((pending,))

    def reserve(self):
        with self._lock:
            if current_thread() is self._owner:
                raise RuntimeError("Cannot schedule a reply from its own worker")
            self._replies += 1
            endpoint = self._current
            return endpoint if self._valid(endpoint) and endpoint.accepted else None

    def release(self, endpoint):
        with self._lock:
            self._replies -= 1
            if endpoint is self._current:
                self._current = None

    def invoke(self, endpoint, reply, *args):
        with self._lock:
            self._owner = current_thread()
        self._request.endpoint = endpoint
        try:
            return reply(*args)
        finally:
            del self._request.endpoint

    def _valid(self, endpoint):
        return (
            endpoint is not None and endpoint is self._current
            and endpoint.generation is self._agent._generation
            and self._agent.generator is not None
        )

    def arm(self, endpoint, listening):
        with self._lock:
            if not self._valid(endpoint) or endpoint.stream is not None:
                return
            endpoint.stream = listening.stream
            if listening.stream is None or listening.size < TICK or not len(listening.tail):
                endpoint.bypass = "no_residual"
            elif self._replies or (self._pending is not None and not self._pending.done()):
                endpoint.bypass = "busy"
            else:
                tail = listening.tail.copy()
                endpoint.tail = tail.tobytes()
                endpoint.submitted = perf_counter()
                endpoint.future = self._pending = self._agent.worker.submit(
                    self._finish, endpoint, tail
                )
                endpoint.future.add_done_callback(self._done)
                self._counts["submitted"] += 1
                return
            self._counts[endpoint.bypass] += 1

    def _done(self, future):
        with self._lock:
            if self._pending is future:
                self._pending = None

    def _finish(self, endpoint, tail):
        with self._lock:
            self._owner = current_thread()
            if not self._valid(endpoint):
                self._counts["skipped"] += 1
                return None
        endpoint.started = perf_counter()
        try:
            result = endpoint.stream.finish(tail)
        except BaseException:
            with self._lock:
                self._counts["failed"] += 1
            raise
        finally:
            endpoint.finished = perf_counter()
        with self._lock:
            if not self._valid(endpoint):
                self._counts["discarded"] += 1
                return None
        return result

    def take(self, samples, text):
        self.last = {"status": "replay"}
        with self._lock:
            endpoint = getattr(self._request, "endpoint", None)
            accepted = self._valid(endpoint) and endpoint.accepted
            if accepted:
                self._current = None
        if accepted:
            stream, origin = self._base.take(samples, text)
            if origin == "replay":
                return stream, origin
            if stream is endpoint.stream:
                if endpoint.future is None:
                    self.last = {"status": endpoint.bypass}
                    return stream, origin
                if endpoint.future.done():
                    self.last = endpoint.timing("error")
                    scores = endpoint.future.result(timeout=0)
                    self.last["status"] = "hit"
                    with self._lock:
                        self._counts["hits"] += 1
                    return _Scores(endpoint, scores), origin
        return TurnEncoder(self._base.runtime).take(samples, text)


class TickOverlap(ToneReplies, AbstractContextManager):
    def __init__(self, agent):
        if agent.control not in ("audio", "mix") or not isinstance(agent.source, TurnEncoder):
            raise ValueError("Expected streaming tone replies with an acoustic control")
        super().__init__(
            agent.worker, _Source(agent), agent.generator, agent.render, agent.vocab,
            agent.stops, agent.system, control=agent.control, audit=agent.audit,
        )
        self._agent = agent

    def invalidate(self):
        super().invalidate()
        self.source.invalidate(keep_listening=True)

    def _schedule(self, turn, current, submit):
        generation, session = self._generation, self._agent._generation

        def valid():
            return (
                generation is self._generation and session is self._agent._generation
                and self.generator is not None
                and self.generator is self._agent.generator and current()
            )

        endpoint = self.source.reserve()
        try:
            if valid():
                return self.worker.submit(
                    self.source.invoke, endpoint, self._reply, turn, valid, submit, perf_counter()
                ).result()
            return None
        finally:
            self.source.release(endpoint)

    def _cue(self, turn, record):
        try:
            return super()._cue(turn, record)
        finally:
            record["tick_overlap"] = self.source.last

    def close(self):
        self.invalidate()
        self.generator = None
        self.source.close()

    def __exit__(self, *exc):
        self.close()
