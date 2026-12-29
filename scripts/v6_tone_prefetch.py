from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from threading import Lock, current_thread
from weakref import ref

from inkling_duplex.tone_reply import ToneReplies
from scripts import v6_tone_generate as greedy


@dataclass(slots=True)
class _Counters:
    submitted: int = 0
    published: int = 0
    peak: int = 0
    scheduled_ns: int = 0
    read_ns: int = 0
    drain_ns: int = 0
    drained: int = 0
    cancelled: bool = False
    closed: bool = False

    def snapshot(self):
        return {
            "submitted": self.submitted,
            "published": self.published,
            "discarded": self.submitted - self.published if self.closed else 0,
            "pending": 0 if self.closed else self.submitted - self.published,
            "peak_pending": self.peak,
            "schedule_s": self.scheduled_ns / 1e9,
            "read_s": self.read_ns / 1e9,
            "drain_s": self.drain_ns / 1e9,
            "drained": self.drained,
            "cancelled": self.cancelled,
            "closed": self.closed,
        }


class _Revoked(Exception):
    pass


class PrefetchStream(greedy.TokenStream):
    def __init__(self, generator, prompt_ids, tone, stops, cap, *, current=None):
        if current is not None and not callable(current):
            raise TypeError("Expected a callable ownership check")
        super().__init__(generator, prompt_ids, tone, stops, cap)
        self._owner = current_thread()
        self._publication = Lock()
        self._current = current
        self._pending = deque()
        self._counts = _Counters()
        self._advancing = False
        self._active = self._setup = greedy.perf_counter_ns() - self._start

    @property
    def metrics(self):
        return self._counts.snapshot()

    def cancel(self):
        with self._publication:
            self._counts.cancelled = True

    def _check(self, current):
        if not self._counts.cancelled and current is not None and not current():
            self.cancel()
        if self._counts.cancelled:
            raise _Revoked

    def _on_owner(self):
        if current_thread() is not self._owner:
            raise RuntimeError("Only the decoding thread can consume or close the stream. Use cancel() instead")

    def close(self):
        if self.closed:
            return
        self._on_owner()
        if self._advancing:
            self.cancel()
            return
        self._release()

    def _release(self):
        if self.closed:
            return
        try:
            if self._pending:
                start = greedy.perf_counter_ns()
                self._generator._mx.eval(*(value for pair in self._pending for value in pair))
                self._counts.drain_ns += greedy.perf_counter_ns() - start
                self._counts.drained += len(self._pending)
        finally:
            self._counts.closed = True
            self._pending.clear()
            self._current = None
            super().close()

    def _schedule(self, ids):
        start = greedy.perf_counter_ns()
        model = self._generator
        mx = model._mx
        hidden = model._text.model(ids, cache=self._cache)[:, -1, :]
        logits = model._text.model.embed_tokens.as_linear(hidden)
        if self._tone is not None:
            logits = model._head(hidden, logits, self._tone)
        choice = mx.argmax(logits, axis=-1)
        valid = mx.all(mx.isfinite(logits))
        self._check(self._current)
        mx.async_eval(choice, valid)
        self._pending.append((choice, valid))
        self._counts.submitted += 1
        self._counts.peak = max(self._counts.peak, len(self._pending))
        self._counts.scheduled_ns += greedy.perf_counter_ns() - start

    def _step(self):
        mx = self._generator._mx
        self._check(self._current)
        if not self._pending:
            self._schedule(mx.array([self._input], dtype=mx.int32))
            self._input = None
        choice, valid = self._pending[0]
        if self._index + 1 < self._cap:
            self._check(self._current)
            self._schedule(choice.astype(mx.int32).reshape((1, 1)))
        start = greedy.perf_counter_ns()
        if not valid.item():
            raise FloatingPointError("Nonfinite greedy logits")
        token = int(choice.item())
        self._counts.read_ns += greedy.perf_counter_ns() - start
        self._pending.popleft()
        return token

    def __next__(self):
        if self.closed:
            raise StopIteration
        self._on_owner()
        if self._advancing:
            raise RuntimeError("Recursive token request")
        self._advancing = True
        begin = greedy.perf_counter_ns()
        current = self._current
        try:
            token = self._step()
            index = self._index
            self._index += 1
            stopped = token in self._stops
            reason = "stop" if stopped else "length" if self._index == self._cap else None
            if reason is not None:
                self._release()
            end = greedy.perf_counter_ns()
            self._active += end - begin
            event = greedy.TokenEvent(
                token_id=token,
                index=index,
                is_stop=stopped,
                finish_reason=reason,
                step_s=(end - begin) / 1e9,
                elapsed_s=(end - self._start) / 1e9,
                active_s=self._active / 1e9,
                setup_s=self._setup / 1e9,
            )
            self._check(current)
            with self._publication:
                if self._counts.cancelled:
                    raise _Revoked
                self._counts.published += 1
                return event
        except _Revoked:
            self._release()
            raise StopIteration from None
        except BaseException:
            self._release()
            raise
        finally:
            self._advancing = False


class PrefetchGenerator:
    def __init__(self, generator, *, borrowed=False):
        if not isinstance(generator, greedy.ToneGenerator):
            raise TypeError("Expected an existing ToneGenerator")
        if os.environ.get("MLX_ENABLE_TF32") != "0":
            raise RuntimeError("Start a fresh process with MLX_ENABLE_TF32=0")
        self._base = ref(generator) if borrowed else (lambda: generator)
        self.vocab = generator.vocab
        self._last = None

    @property
    def base(self):
        return self._base()

    @property
    def last(self):
        return None if self._last is None else self._last.snapshot()

    def stream(self, prompt_ids, tone, stops, cap, *, current=None):
        self._last = None
        generator = self.base
        if generator is None:
            raise RuntimeError("The decoder session has ended")
        stream = PrefetchStream(generator, prompt_ids, tone, stops, cap, current=current)
        self._last = stream._counts
        return stream


class PrefetchReplies(ToneReplies):
    def __init__(self, agent):
        super().__init__(
            agent.worker, agent.source, PrefetchGenerator(agent.generator, borrowed=True),
            agent.render, agent.vocab, agent.stops, agent.system,
            control=agent.control, audit=agent.audit,
        )
        self._agent = agent

    def _schedule(self, turn, current, submit):
        generation = self._agent._generation

        def valid():
            return (
                generation is self._agent._generation
                and self._agent.generator is not None
                and self._agent.generator is self.generator.base
                and current()
            )

        return super()._schedule(turn, valid, submit)

    def _consume(self, events, tokens, row, start, current, submit):
        def owned():
            events._current = current
            for token in events:
                yield token
            if events.metrics["cancelled"]:
                raise _Revoked

        try:
            return super()._consume(owned(), tokens, row, start, current, submit)
        except _Revoked:
            return None
        finally:
            events.close()
            row["prefetch"] = events.metrics
