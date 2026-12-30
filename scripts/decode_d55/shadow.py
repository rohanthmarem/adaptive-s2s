from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from time import perf_counter_ns, thread_time_ns

from . import TICK, require


ELIGIBLE = range(3, 7)
STOPS = (248046, 248044)
LIMIT = 16


@dataclass(frozen=True)
class Frozen:
    ids: tuple[int, ...] = field(repr=False)
    log: dict


def empty():
    return dict(work=[], streams=[], observations=[], skipped=Counter(), late_steps=0,
                winner=None, watermark=None)


class Shadow:
    def __init__(self, turn, render, cue, open_stream, synchronize, *,
                 now=perf_counter_ns, special=(), invalid=()):
        self.turn, self.render, self.cue = turn, render, cue
        self.open, self.sync, self.now = open_stream, synchronize, now
        self.special, self.invalid = frozenset(special), tuple(invalid)
        self.log = empty()
        self._sequence = 0
        self._seen = set()
        self._watermark = (0, 0)
        self._prompt = self._stream = self._owner = None
        self._lease = ExitStack()
        self._ids = []
        self._done = False
        self._tick = self._steps = 0
        self._ready = 0

    def _record(self, kind, stream, ordinal, start, thread, deadline=None):
        end = self.now()
        require(end >= start, "shadow clock")
        self.log["work"].append(dict(kind=kind, stream=stream, ordinal=ordinal,
                                     start=start, end=end, deadline=deadline, thread_cpu=thread_time_ns() - thread))
        return end

    def _finish(self, status, deadline=None):
        if self._stream is not None:
            start, thread = self.now(), thread_time_ns()
            self._stream = None
            self._lease.close()
            self.sync()
            self._owner["status"] = status
            self._record("close", self._owner["stream"], 0, start, thread, deadline)

    def _discard(self, status, deadline=None):
        if self._owner is not None and status == "revised":
            self._owner["superseded"] = True
        self._finish(status, deadline)
        self._prompt = self._owner = None
        self._ids.clear()

    def observe(self, turn, samples, partial, scores, ready_ns, *, sequence=None, next_tick_ns=None):
        start, thread = self.now(), thread_time_ns()
        require(not self._done and turn == self.turn, "inactive shadow")
        require(type(ready_ns) is int and 0 <= ready_ns <= start and type(samples) is int and
                samples > 0 and samples % TICK == 0 and isinstance(partial, str), "watermark")
        seq = self._sequence + 1 if sequence is None else sequence
        require(type(seq) is int and seq >= 1, "sequence")
        self._sequence = max(self._sequence, seq)
        if seq not in ELIGIBLE:
            self.log["skipped"]["outside"] += 1
            return
        if (samples, seq) <= self._watermark or seq in self._seen:
            self.log["skipped"]["stale"] += 1
            return
        self._watermark = (samples, seq)
        self._seen.add(seq)
        valid = partial.strip() and not any(marker in partial for marker in self.invalid)
        prompt = tuple(map(int, self.render(partial.strip()))) if valid else ()
        key = None
        if 1 <= len(prompt) <= 224:
            code = self.cue(scores)
            require(type(code) is int and 0 <= code < 4, "cue")
            key = (prompt, code)
        end = self._record("render", seq, 0, start, thread, next_tick_ns)
        changed = self._prompt != key
        if changed:
            self._discard("revised", next_tick_ns)
            self._prompt = key
        if key is None:
            self.log["skipped"]["invalid"] += 1
        elif not changed:
            self.log["skipped"]["same"] += 1
        self._ready = max(ready_ns, start, end, self.now())
        self.log["observations"].append(dict(sequence=seq, samples=samples, ready=ready_ns,
                                             observed=start, rendered=end, applied=self._ready,
                                             changed=changed, valid=key is not None))

    def _step(self, start, deadline):
        thread = thread_time_ns()
        if self._owner is None:
            require(len(self.log["streams"]) < 4, "draft count")
            self._owner = dict(stream=self._watermark[1], status="active", superseded=False)
            self.log["streams"].append(self._owner)
            self._stream = iter(self._lease.enter_context(self.open(*self._prompt)))
        token = next(self._stream)
        self.sync()
        require(type(token) is int and 0 <= token < 248320, "draft id")
        status = None
        if token in STOPS:
            status = "stop"
        elif token >= 248044 or token in self.special:
            status = "special"
        elif len(self._ids) + 1 == LIMIT:
            status = "cap"
        ordinary = status in (None, "cap")
        ordinal = len(self._ids) + 1 if ordinary else 0
        end = self._record("step", self._owner["stream"], ordinal, start, thread, deadline)
        if ordinary:
            self._ids.append((token, end))
        if status:
            self._owner["terminal_at"] = end
            self._finish(status, deadline)

    def advance(self, now_ns, next_tick_ns, *, ended=lambda: False):
        require(not self._done and now_ns <= self.now() and next_tick_ns >= self._tick, "tick order")
        if next_tick_ns != self._tick:
            self._tick, self._steps = next_tick_ns, 0
        try:
            while self._prompt is not None and self._steps < 2:
                if self._owner is not None and self._stream is None:
                    return
                if ended():
                    return
                start = self.now()
                require(start >= max(self._ready, now_ns), "step causality")
                if next_tick_ns - start < (50_000_000 if self._owner is None else 25_000_000):
                    self.log["skipped"]["slack"] += 1
                    return
                self._steps += 1
                self._step(start, next_tick_ns)
        except BaseException:
            self.cancel()
            raise

    def seal(self, end_ns, *, latest=None):
        require(not self._done and 0 <= end_ns <= self.now(), "seal clock")
        self._done = True
        pending = latest is not None and latest > self._watermark
        if pending:
            self.log["skipped"]["pending"] += 1
            if self._owner is not None:
                self._owner["superseded"] = True
        effective = latest if pending else self._watermark
        self.log["watermark"] = list(effective) if effective != (0, 0) else None
        self._finish("sealed")
        self.log["late_steps"] = sum(r["kind"] == "step" and r["end"] > end_ns for r in self.log["work"])
        ids = ()
        if (not pending and self._owner is not None and self._ready <= end_ns
                and (self._owner["status"] != "special" or self._owner["terminal_at"] > end_ns)):
            ids = tuple(token for token, finish in self._ids if finish <= end_ns)
            if ids:
                self.log["winner"] = self._owner["stream"]
        self._discard("sealed")
        return Frozen(ids, self.log)

    def cancel(self):
        self._done = True
        self._discard("cancelled")
