from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil
from statistics import mean, median
from threading import Lock, current_thread


RATE = 16000
FRAME = 512
TICK = 1280
SILENCE = 9728
PANEL = 50
REASONS = frozenset({
    "no_offer", "declined", "revision", "resumed", "text", "prompt", "code", "no_lead", "opportunity",
})


@dataclass(frozen=True, slots=True, repr=False)
class Evidence:
    status: str
    start: int
    stop: int
    last_voice: int
    pcm: bytes
    text: str = ""
    words: tuple = ()
    score_bytes: bytes = b""
    code: int | None = None
    prompt: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True, repr=False)
class _Prefix:
    samples: int
    digest: bytes
    scores: object
    text: str
    revision: int


@dataclass(frozen=True, slots=True, repr=False)
class _Offer:
    prefix: _Prefix
    start: int
    last_voice: int
    trigger_ns: int


class Observer:
    def __init__(self):
        self._lock = Lock()
        self._handle = self._owner = self._active = None
        self._lines = {}
        self._text = ""
        self._revision = 0
        self._prefix = self._offer = self._endpoint = None
        self._invalid = self._resumed = self._graded = False

    def _check(self):
        if self._invalid or self._graded:
            raise ValueError("Invalid or retired stream observation")

    def attach(self, stream):
        handle = getattr(stream, "_handle", None)
        listen = getattr(stream, "add_listener", None)
        with self._lock:
            self._check()
            if self._owner is not None or type(handle) is not int or not callable(listen):
                self._invalid = True
                raise ValueError("Expected one supported Moonshine stream")
            self._owner = current_thread()
            self._handle = handle
        listen(self._receive)

    def _receive(self, event):
        with self._lock:
            try:
                self._check()
                if (
                    current_thread() is not self._owner
                    or type(event.stream_handle) is not int
                    or event.stream_handle != self._handle
                ):
                    raise ValueError("Unexpected event source")
                self._line(type(event).__name__, event.line.line_id, event.line.text)
            except Exception:
                self._invalid = True

    def _line(self, kind, key, text):
        if type(key) is not int or not isinstance(text, str):
            raise ValueError("Invalid transcript event")
        if kind == "LineStarted":
            if self._active is not None or key in self._lines:
                raise ValueError("Repeated or concurrent line")
            self._active = key
        elif kind not in ("LineUpdated", "LineTextChanged", "LineCompleted") or key != self._active:
            raise ValueError("Unexpected transcript event")
        if kind == "LineCompleted":
            self._active = None
        self._lines[key] = text
        merged = " ".join(" ".join(self._lines.values()).split())
        if self._text != merged:
            self._text = merged
            self._revision += 1

    def committed(self, samples, digest, scores):
        with self._lock:
            self._check()
            if (
                self._owner is not current_thread()
                or type(samples) is not int or samples <= 0
                or not isinstance(digest, bytes) or len(digest) != 32
                or (self._prefix is not None and self._prefix.samples >= samples)
            ):
                self._invalid = True
                raise ValueError("Invalid completed push")
            self._prefix = _Prefix(samples, digest, scores, self._text, self._revision)

    def frame(self, start, last_voice, end, now_ns):
        with self._lock:
            self._check()
            if self._endpoint is not None or not 0 <= start <= last_voice <= end:
                raise ValueError("Invalid capture frame")
            if self._offer is not None:
                if start != self._offer.start:
                    raise ValueError("Capture superseded")
                self._resumed |= last_voice != self._offer.last_voice
                return
            previous = self._prefix
            if previous is None:
                return
            if previous.samples > end - FRAME - start:
                raise ValueError("Prefix exceeds delivered audio")
            if (
                5 * FRAME <= end - last_voice <= 11 * FRAME
                and previous.samples >= max(TICK, last_voice - start)
                and previous.scores is not None
                and previous.revision == self._revision
                and previous.text
            ):
                at = now_ns() if callable(now_ns) else now_ns
                self._offer = _Offer(previous, start, last_voice, at)

    def seal(self, now_ns):
        with self._lock:
            self._check()
            if self._endpoint is not None:
                raise ValueError("Repeated endpoint")
            self._endpoint = now_ns

    def grade(self, final, route, render):
        with self._lock:
            self._check()
            if self._endpoint is None:
                raise ValueError("ASR has not reached an endpoint")
            self._graded = True
            offer = self._offer
            if final.status != "ok":
                return "declined", None
            if self._owner is None:
                raise ValueError("Accepted speech without an observed recognizer")
            if offer is None:
                return "no_offer", None
            prefix = offer.prefix
            if (
                final.start != offer.start or final.stop - final.start < prefix.samples
                or len(final.pcm) != 4 * (final.stop - final.start)
                or hashlib.sha256(final.pcm[:4 * prefix.samples]).digest() != prefix.digest
            ):
                raise ValueError("Unmatched observed audio prefix")
            if final.last_voice != offer.last_voice or self._resumed:
                return "resumed", None
            if prefix.revision != self._revision:
                return "revision", None
            if prefix.text != final.text:
                return "text", None
            if not final.prompt:
                return "prompt", None
            if render(prefix.text) != final.prompt:
                raise ValueError("Prompt identity changed")
            if route(prefix.scores) != final.code:
                return "code", None
            remaining = self._endpoint - offer.trigger_ns
            if remaining <= 0:
                return "no_lead", None
            return "opportunity", remaining


@dataclass(frozen=True, slots=True, repr=False)
class Pass:
    arm: str
    proof: Evidence
    verdict: tuple[str, int | None] | None
    max_lateness_ns: int
    asr_wait_ns: int
    peak_pending_samples: int
    cpu_ns: int
    wall_ns: int


def order(index):
    if type(index) is not int or not 0 <= index < PANEL:
        raise ValueError("Unexpected D30 clip index")
    return "AB" if index % 2 == 0 else "BA"


def _summary(values):
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": mean(values),
        "median": median(values),
        "p95": ordered[ceil(len(values) * 0.95) - 1],
        "max": ordered[-1],
    }


class Totals:
    def __init__(self):
        self.pairs = 0
        self.attempted = 0
        self.completed = 0
        self._reasons = Counter()
        self._lead = []
        self._metrics = {arm: defaultdict(list) for arm in "AB"}

    def collect(self, index, measure):
        if self.pairs != index or self.attempted != self.pairs * 2:
            raise ValueError("Cannot retry or reorder a D30 pair")
        passes = []
        for arm in order(index):
            self.attempted += 1
            row = measure(arm)
            if row.arm != arm:
                raise ValueError("Wrong D30 arm returned")
            passes.append(row)
            self.completed += 1
        self.pair(*passes)

    def pair(self, first, second):
        if first.arm + second.arm != order(self.pairs) or first.proof != second.proof:
            raise ValueError("Unmatched D30 pair")
        a, b = (first, second) if first.arm == "A" else (second, first)
        if a.verdict is not None or b.verdict is None:
            raise ValueError("Expected only one observed stream")
        reason, lead = b.verdict
        if (
            reason not in REASONS
            or (reason == "declined") != (b.proof.status != "ok")
            or (reason == "opportunity") != (lead is not None)
            or (lead is not None and (type(lead) is not int or lead <= 0))
        ):
            raise ValueError("Invalid passive outcome")
        for row in (a, b):
            for key in ("max_lateness_ns", "asr_wait_ns", "peak_pending_samples", "cpu_ns", "wall_ns"):
                value = getattr(row, key)
                if type(value) is not int or value < 0:
                    raise ValueError("Invalid passive timing")
                self._metrics[row.arm][key].append(value)
        if lead is not None:
            self._lead.append(lead)
        self._reasons[reason] += 1
        self.pairs += 1

    def summary(self):
        if self.pairs != PANEL:
            raise ValueError("Incomplete D30 comparison")
        return {
            "pairs": self.pairs,
            "passes": self.pairs * 2,
            "opportunities": len(self._lead),
            "outcomes": dict(self._reasons),
            "opportunity_headroom_ns": _summary(self._lead),
            "arms": {arm: {key: _summary(v) for key, v in group.items()} for arm, group in self._metrics.items()},
            "gate_passed": 3 * len(self._lead) >= PANEL,
            "promotion": False,
        }
