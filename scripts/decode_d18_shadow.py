from __future__ import annotations

import math

from scripts.decode_d18_shadow_contract import Capture, Credit, Projection, Request, fingerprint, joined


def finite(*values):
    return all(type(value) in (int, float) and math.isfinite(value) for value in values)


def geometry(capture, through):
    if not isinstance(capture, Capture):
        return "invalid_study"
    fields = (
        capture.turn, capture.revision, capture.sample_origin, capture.capture_start, capture.last_voiced_stop,
        capture.endpoint_stop, capture.received, capture.consumed, capture.wave_samples, capture.full_ticks,
        capture.ignored_tail, capture.slots, capture.slot_width, capture.quiet_frames,
    )
    if not all(type(v) is int and v >= 0 for v in fields):
        return "invalid_study"
    if (
        (capture.rate_hz, capture.frame_samples, capture.tick_samples) != (16000, 512, 1280)
        or capture.consumed > capture.received or through > capture.received
        or not capture.sample_origin <= capture.capture_start < capture.last_voiced_stop < capture.endpoint_stop
        or (capture.endpoint_stop - capture.sample_origin) % capture.frame_samples
    ):
        return "invalid_study"
    if (
        capture.quiet_frames < 19 or capture.received != capture.consumed
        or capture.wave_samples != capture.received or not fingerprint(capture.pcm_sha256)
        or not isinstance(capture.session, str) or not capture.session
    ):
        return "abstain"
    if (
        capture.quiet_frames != 19
        or capture.endpoint_stop - capture.last_voiced_stop != 19 * capture.frame_samples
        or capture.endpoint_stop - capture.capture_start != capture.received
        or divmod(capture.received, capture.tick_samples) != (capture.full_ticks, capture.ignored_tail)
        or capture.slots != (capture.full_ticks + 3) // 4 or capture.slot_width != 772
    ):
        return "invalid_study"
    return None if capture.full_ticks else "abstain"


def arm_gate(pair):
    arms = pair.stock, pair.tap
    if pair.reference_equal is not True or pair.extra_asr_updates != 0:
        return "invalid_study"
    if any(type(a.endpoints) is not int or a.endpoints < 0 for a in arms):
        return "invalid_study"
    if any(a.endpoints == 0 for a in arms):
        return "missing"
    if any(a.endpoints > 1 for a in arms):
        return "split"
    if any(a.abandoned for a in arms):
        return "abandoned"
    if any(a.unfinished for a in arms):
        return "unfinished"
    if any(a.fallback for a in arms):
        return "fallback"
    if pair.current is not True:
        return "revoked"
    return None


def _matched_overlap(pair, trigger, ready):
    stock = pair.stock.asr_return_ms - pair.stock.due_ms
    tap = pair.tap.asr_return_ms - pair.tap.due_ms
    limit = min(stock, tap)
    begin = trigger - pair.tap.due_ms
    complete = ready - pair.tap.due_ms
    raw = max(0, tap - complete)
    capped = max(0, limit - complete)
    upper = max(0, limit - begin)
    return Credit("match" if capped > 0 else "late", capped, upper, raw)


class Observer:
    def __init__(self):
        self.through = 0
        self.latest = ""
        self.trigger = None
        self.request = None
        self.candidate = None
        self.ready = None
        self.submissions = 0
        self.invalid = self.revoked = self.closed = False

    def partial(self, samples, lines, *, stopping=False):
        if stopping or self.revoked or self.closed:
            return
        if isinstance(lines, str):
            lines = (lines,)
        if (
            self.trigger is not None or type(samples) is not int or samples <= 0 or samples < self.through
            or not isinstance(lines, (list, tuple)) or not all(isinstance(line, str) for line in lines)
        ):
            self.invalid = True
            return
        self.through = samples
        self.latest = joined(lines)

    def freeze(self, capture, at_ms, *, busy=False):
        if self.closed or self.revoked or self.invalid or self.trigger is not None:
            return None
        if not finite(at_ms):
            self.invalid = True
            return None
        self.trigger = at_ms
        issue = geometry(capture, self.through)
        self.invalid = issue == "invalid_study"
        latest, self.latest = self.latest, ""
        if issue or busy or not latest:
            return None
        self.request = Request(capture, latest)
        self.submissions += 1
        return self.request

    def complete(self, projection, at_ms):
        if self.closed or self.revoked or self.invalid:
            return
        if (
            self.request is None or self.candidate is not None or not isinstance(projection, Projection)
            or projection.request != self.request or not finite(at_ms) or at_ms < self.trigger
        ):
            self.invalid = True
            return
        self.candidate = projection
        self.ready = at_ms

    def revoke(self):
        self.revoked = True
        self.clear()

    def clear(self):
        self.latest = ""
        self.request = self.candidate = None

    def compare(self, pair, reference):
        if self.closed:
            return Credit("invalid_study")
        self.closed = True
        try:
            if self.invalid:
                return Credit("invalid_study")
            reason = arm_gate(pair)
            if reason:
                return Credit(reason)
            if self.revoked:
                return Credit("revoked")
            if self.trigger is None:
                return Credit("abstain")
            stock, tap = pair.stock, pair.tap
            if (
                not finite(stock.due_ms, stock.asr_return_ms, tap.due_ms, tap.asr_return_ms, pair.flush_ms)
                or stock.asr_return_ms < stock.due_ms
                or not tap.due_ms <= self.trigger <= pair.flush_ms <= tap.asr_return_ms
            ):
                return Credit("invalid_study")
            if self.request is None:
                return Credit("abstain")
            if self.candidate is None or reference is None:
                return Credit("unfinished")
            if self.candidate != reference:
                return Credit("changed")
            return _matched_overlap(pair, self.trigger, self.ready)
        finally:
            self.clear()
