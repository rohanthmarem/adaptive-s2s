from __future__ import annotations

from time import perf_counter_ns as now, process_time_ns as cpu, sleep

import numpy as np

from scripts.decode_d55.capture import Declined, code_for

from . import NS, RATE, TICK, pin, require, sha
from .lane import Refused, bounded


def finalize(source, clock, item, row, stamp, code):
    row["finish_begin"] = stamp()
    try:
        result = item.finish()
    except Declined as failure:
        result, = failure.args
        item.stream.cancel()
    row["recognized"] = stamp()
    identity = row["identity"]
    text, words = result.speech.text, result.speech.words
    row.update(alignment=result.status, word_count=len(words))
    identity.update(final_asr=sha(text.encode()), aligned_words=pin(words))
    if result.status == "ok":
        with source._lock:
            entry, source._latest = source._latest, None
            require(source._reader is clock and source._active is None and entry is not None
                    and entry[0].hex() == identity["input"] and entry[1] == text and entry[2] is item.stream,
                    "listener handoff")
        scores = item.stream.finish(item.tail)
        require(scores.shape == (1, 8) and np.isfinite(scores).all(), "final scores")
        identity.update(listener_scores=sha(np.ascontiguousarray(scores, dtype="<f4")), hard_code=code(scores))
    row.update(cue_ready=stamp(), outcome="complete")
    return text


def drive(source, lane, payload, row, synchronize, *, wait=sleep, code=code_for):
    n, stamp = row["samples"], lane.now
    row["identity"].update(final_asr=None, aligned_words=None, listener_scores=None, hard_code=None)
    clock = source.attach(lane)
    item = None
    try:
        item = clock.begin()
        origin = row["origin"] = stamp()
        for start in range(0, n, TICK):
            stop = min(start + TICK, n)
            due = origin + stop * NS // RATE
            while (left := due - stamp()) > 0:
                wait(left / NS)
            arrived = stamp()
            if stop == n:
                synchronize()
                row["sealed"] = stamp()
            item.push(lane.receive(payload, arrived))
            lane.scored(item.stream._last.copy() if stop < n else None)
        require(item.size == n and len(item.tail) == n % TICK and item.digest.hexdigest() == row["identity"]["input"],
                "listener PCM")
        return finalize(source, clock, item, row, stamp, code)
    except Refused:
        row.update(outcome="refused", alignment="not_finalized", word_count=0)
        row["identity"]["status"] = "asr_timeout"
        return None
    finally:
        try:
            if item is not None and row.get("outcome") != "complete":
                try:
                    if item.stream is not None:
                        item.stream.cancel()
                finally:
                    item.cancel()
        finally:
            clock.close()
            row["closed"] = stamp()
            require(source._reader is None and source._active is None and source._latest is None,
                    "retained listener")


def capture(agent, streams, payload, row, synchronize, cap):
    from decode_live_asr_gamma.pipeline import StreamingASR
    from scripts.decode_d47 import checkpoint

    worker = bounded(row["samples"])
    start = now()
    lane = worker(lambda: StreamingASR.load(**streams), row, cap)
    try:
        row["asr_setup"] = now() - start
        checkpoint(row["memory"], "asr_loaded")
        synchronize()
        before = cpu()
        try:
            return drive(agent.source, lane, payload, row, synchronize)
        finally:
            row["capture_cpu"] = cpu() - before
    finally:
        lane.close()
        checkpoint(row["memory"], "asr_closed")
