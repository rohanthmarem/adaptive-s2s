from __future__ import annotations

from threading import Event
from time import perf_counter_ns, process_time_ns

import decode_live_asr_models as models

from inkling_duplex.speech import INPUT_RATE, VAD_FRAME

from .pipeline import Final, StreamingASR

DETAILS = ("text_ready", "alignment", "service", "begin", "push", "slowest_push")
BILLING = ("frames", "slow_frames", "paced", "native_intervals")
NANO = 1_000_000_000


def ms(ns):
    return {k: round(v / 1e6, 6) for k, v in ns.items()}


def measure(model, audio, *, paced=False):
    if len(audio) == 0:
        raise ValueError("Expected a speech turn")
    if not isinstance(model, StreamingASR):
        result, timing = models.measure(model, audio, paced=paced)
        return (
            Final(result, "control"),
            timing,
            {
                "text_ready": timing["ready"],
                "alignment": 0,
                "service": timing["wall"],
                "begin": 0,
                "push": 0,
                "slowest_push": 0,
                "frames": 0,
                "slow_frames": 0,
                "paced": False,
                "native_intervals": 0,
            },
        )
    waiter = Event()
    cpu = process_time_ns()
    start = perf_counter_ns()
    stream = model.begin()
    begin = perf_counter_ns() - start
    cursor = peak = begin
    slow = longest = work = 0
    try:
        for i in range(0, len(audio), VAD_FRAME):
            block = audio[i : i + VAD_FRAME]
            arrival = (i + len(block)) * NANO // INPUT_RATE
            if paced:
                due = start + arrival - perf_counter_ns()
                if due > 0:
                    waiter.wait(due / NANO)
            t = perf_counter_ns()
            stream.push(block)
            end = perf_counter_ns()
            spent = end - t
            work += spent
            slow += int(spent > VAD_FRAME * NANO // INPUT_RATE)
            longest = max(longest, spent)
            cursor = end - start if paced else max(cursor, arrival) + spent
            peak = max(peak, cursor - arrival)
        submitted = perf_counter_ns()
        text = stream.finish_text()
        released = perf_counter_ns()
        result = stream.finish()
    finally:
        stream.cancel()
    done = perf_counter_ns()
    elapsed_cpu = process_time_ns() - cpu
    if text != result.speech.text:
        raise ValueError("Word cues changed the earlier transcript")
    tail = (submitted - start if paced else cursor) - arrival
    flush = done - submitted
    costs = ms(
        {
            "text_ready": tail + (released - submitted),
            "alignment": done - released,
            "service": begin + work + flush,
            "begin": begin,
            "push": work,
            "slowest_push": longest,
        }
    )
    costs.update(
        frames=(len(audio) + VAD_FRAME - 1) // VAD_FRAME,
        slow_frames=slow,
        paced=paced,
        native_intervals=stream.native_intervals,
    )
    timing = ms(
        {
            "ready": tail + flush,
            "wall": done - start,
            "cpu": elapsed_cpu,
            "flush": flush,
            "tail": tail,
            "max_backlog": max(peak, tail),
        }
    )
    return result, timing, costs
