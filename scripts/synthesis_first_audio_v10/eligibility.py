from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from time import monotonic_ns

FRAME = 512
RATE = 16000


def normalized(text):
    return " ".join(text.split())


@dataclass(frozen=True)
class Snapshot:
    text: str
    words: tuple
    joined: str | None = None
    segment: str | None = None

    @classmethod
    def partial(cls, lines):
        text = normalized(" ".join(line.text or "" for line in lines))
        words = ()
        if text and all(line.words for line in lines if normalized(line.text or "")):
            words = tuple(
                (w.word.strip(), float(w.start), float(w.end))
                for line in lines for w in (line.words or ()) if w.word.strip()
            )
            if " ".join(w[0] for w in words) != text:
                words = ()
        return cls(text, words)

    @classmethod
    def endpoint(cls, speech):
        return cls(speech.text, speech.words, speech.joined, speech.segment)


class Opportunity:
    def __init__(self, clock=monotonic_ns):
        self.clock = clock
        self.lock = Lock()
        self.origin = self.latest = self.candidate = self.final = None
        self.trigger = self.dispatch = self.returned = self.cancelled = None
        self.invalid = None
        self.timeline = []
        self.previous = None
        self.next_quiet = 0
        self.voiced = 0
        self.index = None

    def reject(self, reason, at):
        if self.candidate is not None and self.invalid is None:
            self.invalid, self.cancelled = reason, at

    def partial(self, value, consumed):
        with self.lock:
            now = self.clock()
            if self.returned is not None or self.origin is None or consumed <= 0:
                raise ValueError("Partial outside capture")
            if self.timeline and consumed <= self.timeline[-1][0]:
                raise ValueError("Repeated or reordered native pass")
            if self.candidate is not None and value.text != self.candidate.text:
                self.reject("revised", now)
            self.timeline.append((consumed, now))
            self.latest = value

    def frame(self, stop, quiet):
        with self.lock:
            now = self.clock()
            if self.returned is not None or stop % FRAME or stop < FRAME:
                raise ValueError("Not an active VAD frame")
            if self.previous is None:
                if quiet:
                    raise ValueError("Missing voiced onset")
                self.origin = now
            elif stop != self.previous + FRAME:
                raise ValueError("Noncontiguous VAD frame")
            if quiet and quiet != self.next_quiet:
                raise ValueError("Nonadjacent quiet interval")
            self.previous = stop
            self.next_quiet = quiet + 1
            if not quiet:
                self.voiced += 1
                self.reject("resumed", now)
            if quiet == 2 and self.voiced >= 4 and self.trigger is None:
                self.trigger = (stop, now)
                if self.latest is not None and self.latest.text:
                    self.candidate = self.latest
                    self.index = len(self.timeline) - 1
                    self.dispatch = self.clock()

    def finish(self, value, at):
        with self.lock:
            if self.returned is not None or self.origin is None:
                raise ValueError("Bad recognition terminal")
            self.returned, self.final = at, value
            if value is None:
                self.reject("abandoned", at)
            elif self.candidate and self.candidate.text != value.text:
                self.reject("final_changed", at)

    def receipt(self):
        with self.lock:
            if self.returned is None:
                raise ValueError("Unfinished observation")
            end = self.returned
            trigger, gate = self.trigger or (None, None)
            ready = self.timeline[self.index][1] if self.index is not None else None
            stamps = [self.origin, *(t for _, t in self.timeline), end]
            if stamps != sorted(stamps) or (gate is not None and not self.origin <= gate <= end):
                raise ValueError("Inverted wall clock")
            sent = self.candidate is not None
            if sent and not self.origin <= ready <= gate <= self.dispatch <= (self.cancelled or end) <= end:
                raise ValueError("Noncausal dispatch")
            outcome = self.invalid or ("match" if sent else "no_partial" if gate else "no_gate")
            strict = bool(sent and self.final and self.candidate.words and self.final.words)
            duration = ((self.cancelled or end) - self.dispatch) if sent else 0

            def offset(t):
                return (t - self.origin) / 1e6 if t is not None else None

            return {
                "reason": outcome, "sent": sent, "trigger_sample": trigger, "selected": self.index,
                "partial_returns": [[count, offset(t)] for count, t in self.timeline],
                "gate_ms": offset(gate), "availability_ms": offset(ready), "dispatch_ms": offset(self.dispatch),
                "terminal_ms": offset(end), "revoke_ms": offset(self.cancelled), "at_risk_ms": duration / 1e6,
                "strict_available": strict, "strict_match": strict and self.candidate == self.final and not self.invalid,
            }
