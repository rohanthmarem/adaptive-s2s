from __future__ import annotations

from bisect import bisect_right
from time import perf_counter_ns, process_time_ns, sleep

import numpy as np

from inkling_duplex.tone_reply import _MARKERS
from inkling_duplex.tone_router import route_tone
from scripts.reasoning_audio_repair.common import require, sha


SAMPLES = 79_680
TICK = 1280
RATE = 16_000
ENDPOINTS = (*range(TICK, SAMPLES, TICK), SAMPLES)
ARRIVALS = tuple(n * 10**9 // RATE for n in ENDPOINTS)


class Meter:
    def __init__(self, backend, now):
        self.backend = backend
        self.now = now
        self.item = None

    def begin(self):
        require(self.item is None, "duplicate_begin")
        start = self.now()
        self.item = self.backend.begin()
        self.begin_ns = self.now() - start
        return self

    def push(self, block):
        begin = self.now()
        self.item.push(block)
        self.asr_ns = self.now() - begin

    def finish(self):
        start = self.now()
        result = self.item.finish()
        self.finish_ns = self.now() - start
        return result

    def cancel(self):
        self.item.cancel()

    def close(self):
        start = self.now()
        self.backend.close()
        self.item = None
        self.close_ns = self.now() - start


def consume(source, clock, item, final, expected_pcm):
    require(final.status == "ok" and final.speech is not None, "unusable_asr")
    text = final.speech.text
    require(isinstance(text, str) and text.strip() and not any(tag in text for tag in _MARKERS), "asr_text")
    with source._lock:
        handoff = source._latest
        source._latest = None
        require(source._reader is clock and source._active is None and handoff is not None
                and handoff[0].hex() == expected_pcm
                and handoff[1] == text and handoff[2] is item.stream and item.size == SAMPLES
                and len(item.tail) == SAMPLES % TICK, "stale_listener")
    logits = item.stream.finish(item.tail)
    require(logits.shape == (1, 8), "listener_shape")
    code = int(route_tone(logits).codes[0])
    return text, {
        "tick_source": "stream", "input_samples": item.size, "input_pcm_sha256": handoff[0].hex(),
        "asr_sha256": sha(text.encode()), "speech_sha256": sha(np.ascontiguousarray(logits, dtype="<f4")),
        "code": code,
    }


def capture(source, backend, payload, expected_pcm, trace, now=perf_counter_ns, wait=sleep):
    meter = Meter(backend, now)
    clock = None
    try:
        require(type(payload) is bytes and len(payload) == SAMPLES * 4, "input_extent")
        clock = source.attach(meter)
        item = clock.begin()
        offset = 0
        trace["blocks"] = []
        cpu = process_time_ns()
        origin = now()
        for stop, due in zip(ENDPOINTS, ARRIVALS, strict=True):
            while (left := origin + due - now()) > 0:
                wait(left / 1e9)
            begin = now()
            block = np.frombuffer(payload[offset:4 * stop], dtype="<f4")
            item.push(block)
            trace["blocks"].append([begin - origin, now() - origin, meter.asr_ns])
            offset = 4 * stop
        trace["finish_begin_ns"] = now() - origin
        final = item.finish()
        trace["recognized_ns"] = now() - origin
        text, trace["cue"] = consume(source, clock, item, final, expected_pcm)
        trace["cue_ns"] = now() - origin
    finally:
        if clock is None:
            meter.close()
        else:
            clock.close()
    trace["closed_ns"] = now() - origin
    trace["capture_cpu_ns"] = process_time_ns() - cpu
    trace.update(asr_begin_ns=meter.begin_ns, asr_finish_ns=meter.finish_ns, asr_close_ns=meter.close_ns)
    require(source._reader is None and source._active is None and source._latest is None
            and all(getattr(backend, name) is None for name in ("active", "decoder", "runtime", "head")),
            "asr_not_closed")
    trace["asr_closed"] = True
    return origin, text


def pacing(trace):
    times = trace["blocks"]
    require(len(times) == len(ARRIVALS), "block_count")
    elapsed, asr, late, queued, pending = [], [], [], [], []
    previous = 0
    for i, (due, (begin, end, cost)) in enumerate(zip(ARRIVALS, times, strict=True)):
        require(all(type(t) is int for t in (begin, end, cost)) and max(due, previous) <= begin
                and 0 <= cost <= end - begin, "arrival_order")
        elapsed.append(end - begin)
        asr.append(cost)
        late.append(begin - due)
        queued.append(bisect_right(ARRIVALS, begin) - i - 1)
        pending.append(bisect_right(ARRIVALS, end) - i - 1)
        previous = end
    finish, recognized, cue, closed = (trace[k + "_ns"] for k in ("finish_begin", "recognized", "cue", "closed"))
    require(all(type(t) is int for t in (finish, recognized, cue, closed))
            and previous <= finish <= recognized <= cue <= closed, "capture_order")
    require(0 <= trace["asr_finish_ns"] <= recognized - finish and 0 <= trace["asr_close_ns"] <= closed - cue,
            "asr_clock")
    return {
        "blocks": len(times), "max_queued_behind_current": max(queued),
        "max_pending_after_push": max(pending),
        "over_80ms": sum(t > 80_000_000 for t in elapsed),
        "late_starts_over_80ms": sum(t > 80_000_000 for t in late),
        "ns": {
            "push": sum(elapsed), "asr_push": sum(asr), "listener_and_dispatch": sum(elapsed) - sum(asr),
            "asr_begin": trace["asr_begin_ns"], "asr_finish": trace["asr_finish_ns"],
            "asr_close": trace["asr_close_ns"],
            "max_push": max(elapsed), "max_asr_push": max(asr), "max_lateness": max(late),
            "final_lateness": late[-1], "backlog_at_end": previous - ARRIVALS[-1],
            "finish": recognized - finish, "end_to_recognition": recognized - ARRIVALS[-1],
            "cue": cue - recognized, "close": closed - cue, "capture_cpu": trace["capture_cpu_ns"],
        },
    }
