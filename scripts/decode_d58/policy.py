from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns, process_time_ns


VOCAB = 248320
CLIP = 32768
CAP = 192
STOPS = (248046, 248044)
BUDGET = 20


class Revoked(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Branch:
    token: int
    hidden: object
    state: list
    oracle: list | None = None


def permitted(attempts, hits):
    return attempts < BUDGET and 3 * attempts - 10 * hits < 30


def valid(token, width=VOCAB):
    if type(token) is not int or not 0 <= token < width:
        raise ValueError("Invalid next ID")


class Guide:
    _head = None
    vocab = VOCAB

    def __init__(self, target, draft, boundary, stops=STOPS, cap=CAP):
        if target.vocab != VOCAB or tuple(stops) != STOPS or type(cap) is not int or not 1 <= cap <= CAP:
            raise ValueError("Expected the registered target, stop IDs and generation bound")
        self.target = target
        self.draft = draft
        self._text = target._text
        self.boundary = boundary
        self.cap = cap
        self.shifts = []
        self.cache = self.last = self.pending = None
        self.closed = self.terminal = self.disabled = False
        self.kinds = []
        self.checks = []
        self.hits = 0
        self.guesses = []

    @property
    def attempts(self):
        return len(self.checks)

    def current(self):
        if self.closed or not self.boundary.current():
            raise Revoked("Expired D58 generation")

    def retire(self):
        self.pending = None
        self.shifts.clear()
        if not self.disabled:
            self.disabled = True
            self.draft.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.retire()
        finally:
            if self.cache is not None:
                self.cache.clear()
            self.cache = self.last = self._text = None
            self.target.close()

    def validate(self, branch):
        valid(branch.token)
        if (type(branch.state) is not list or len(branch.state) != len(self.cache)
                or branch.hidden is None or any(v is None for v in branch.state)):
            raise ValueError("Invalid target state")

    def publish(self, branch, kind, shifted=()):
        self.validate(branch)
        self.current()
        if branch.state is not self.cache:
            self.cache[:] = branch.state
        self.target.committed(branch, self.cache)
        self.current()
        self.kinds.append(kind)
        self.last = branch.token
        self.terminal = self.last in STOPS or len(self.kinds) >= self.cap
        if self.terminal:
            self.retire()
        elif not self.disabled:
            self.shifts.append((branch.hidden, (*shifted, self.last)))
        self.current()
        return self.last

    def pair(self):
        self.current()
        size = sum(len(tokens) for _, tokens in self.shifts)
        check = dict(after=len(self.kinds), shift=size, match=False, used=False)
        start, cpu = perf_counter_ns(), process_time_ns()
        guess = self.draft.next_id(tuple(self.shifts))
        check.update(draft_cpu_ns=process_time_ns() - cpu, draft_ns=perf_counter_ns() - start)
        self.shifts.clear()
        self.current()
        valid(guess, getattr(self.draft, "width", VOCAB))
        self.guesses.append(guess)
        start, cpu = perf_counter_ns(), process_time_ns()
        first, second = self.target.pair(self.last, guess, self.cache)
        check.update(verify_cpu_ns=process_time_ns() - cpu, verify_ns=perf_counter_ns() - start)
        self.current()
        self.validate(first)
        self.validate(second)
        if first.state is second.state or first.state is self.cache or second.state is self.cache:
            raise ValueError("Aliased speculative cache")
        check["match"] = first.token == guess
        self.checks.append(check)
        if check["match"]:
            self.pending = second
        return self.publish(first, "pair")

    def _decision(self, tokens, cache, tone):
        try:
            if self.cache is None and not self.closed and type(cache) is list:
                self.cache = cache
            self.current()
            if (self.terminal or tone is not None or type(cache) is not list or not cache or self.cache is not cache
                    or type(tokens) is not list or not tokens or len(tokens) > 224
                    or (self.kinds and tokens != [self.last])):
                raise ValueError("Changed D58 input or expired cache")
            for token in tokens:
                valid(token)
            if not self.kinds:
                return self.publish(self.target.prefill(tokens, cache), "prefill", tokens[1:])
            if not self.disabled and not self.boundary.open_for(self.last):
                self.retire()
            self.current()
            if self.pending is not None:
                branch, self.pending = self.pending, None
                self.checks[-1]["used"] = True
                self.hits += 1
                return self.publish(branch, "bonus")
            if self.disabled or len(self.kinds) + 2 > self.cap or not permitted(self.attempts, self.hits):
                self.retire()
                self.current()
                return self.publish(self.target.single(self.last, cache), "single")
            return self.pair()
        except BaseException:
            self.close()
            raise
