from __future__ import annotations

import math
from threading import Event
from time import perf_counter_ns, process_time_ns

import decode_live_asr_metrics as metrics
import decode_live_asr_panel as panel
import numpy as np

from inkling_duplex.live import SharedASR
from inkling_duplex.speech import RecognizedSpeech, StaticTurnEnd, WhisperWordRecognizer
from inkling_duplex.turn_capture import TurnCapture
from inkling_duplex.turns import TurnSettings, TurnTaker

from ..efficient.thread_count import threads
from .guard import ExactZeroASR, all_zero
from .plan import CHUNK, RATE


def end_time(n):
    t = n / RATE
    return math.nextafter(t, math.inf) if int(t * RATE) < n else t


def record(result):
    return {
        "text": bool(result.text), "words": len(result.words),
        "digest": panel.signature([result.text, result.words, result.joined, result.segment]),
    }


class Whisper(WhisperWordRecognizer):
    def __init__(self, path):
        super().__init__(model_name=str(path), align_ctc=False)
        self.words_calls = self.repeats = 0

    def words(self, audio16):
        self.words_calls += 1
        return super().words(audio16)

    def transcribe(self, audio16):
        self.repeats += 1
        return super().transcribe(audio16)


def route(recognizer, arm):
    raw = SharedASR(recognizer, numeric_spacing=False)
    return raw, ExactZeroASR(raw, RecognizedSpeech("", ())) if arm == "zero" else raw


def drain(handle):
    with handle._changed:
        if not handle._changed.wait_for(lambda: not handle.metrics()["draining"], timeout=4):
            raise TimeoutError("Cancelled stream did not drain")
        return handle.metrics()


def measured(adapter, recognizer, arm, row, audio):
    raw, asr = route(recognizer, arm)
    capture = TurnCapture(adapter)
    span = lambda a, b: audio[int(a * RATE):int(b * RATE)]
    before = recognizer.words_calls, recognizer.repeats
    callback = lag = 0
    waiter = Event()
    cpu = process_time_ns()
    origin = perf_counter_ns()
    try:
        for i in range(0, len(audio), CHUNK):
            pos = min(i + CHUNK, len(audio))
            due = origin + pos * 10**9 // RATE
            wait = due - perf_counter_ns()
            if wait > 0:
                waiter.wait(wait / 1e9)
            start = perf_counter_ns()
            capture.advance(0.0, end_time(pos), span)
            stop = perf_counter_ns()
            lag = max(lag, start - due)
            callback = max(callback, stop - start)
            if capture._turn is None:
                raise RuntimeError("Capture dropped incoming audio")
        handle = capture._turn
        begin = perf_counter_ns()
        result = asr.recognition(0.0, end_time(len(audio)), audio, capture=capture)
        delivered = perf_counter_ns()
        retired = capture._turn is None
        capture.reset()
        trace = drain(handle)
        finished = perf_counter_ns()
        cpu = process_time_ns() - cpu
    finally:
        capture.reset()
        asr.close()
    heard = metrics.tokens(result.text)
    ref = row.get("ref")
    edits = (len(heard) - 1 if ref in heard else max(1, len(heard))) if ref else None
    return {
        "id": row["id"], "kind": row["kind"], "samples": len(audio), "lexical": len(heard),
        "edits": edits, "output": record(result), "blocked": getattr(asr, "blocked", 0),
        "calls": raw.calls, "repeat_transcriptions": recognizer.repeats - before[1],
        "word_calls": recognizer.words_calls - before[0], "retired": retired, "trace": trace,
        "threads": threads(), "ms": {
            "endpoint": (delivered - due) / 1e6, "resolve": (delivered - begin) / 1e6,
            "drain": (finished - delivered) / 1e6, "cpu": cpu / 1e6, "wall": (finished - origin) / 1e6,
            "callback": callback / 1e6, "arrival_lag": lag / 1e6,
        },
    }


def admitted(voice, rows, waves, continuous):
    end = StaticTurnEnd()
    observed = []
    for batch in ([rows] if continuous else [[row] for row in rows]):
        spans = []
        data = []
        cursor = 0
        for i, row in enumerate(batch):
            audio = waves[row["id"]]
            pad = -len(audio) % CHUNK + (24 * CHUNK if i == len(batch) - 1 else 0)
            piece = np.pad(audio, (0, pad))
            data.append(piece)
            spans.append((row, cursor, cursor + len(piece)))
            cursor += len(piece)
        samples = np.concatenate(data)
        voice.reset()

        def prob(a, b):
            return end.probability(samples[int(a * RATE):int(b * RATE)])

        taker = TurnTaker(TurnSettings(end_silence_s=0.608), lambda a, b: "", prob)
        for row, start, stop in spans:
            peak = 0.0
            opens = endpoints = exact = crossing = 0
            carried = taker.turn_open
            for i in range(start, stop, CHUNK):
                score = float(voice.feed(samples[i : i + CHUNK]))
                if not 0 <= score <= 1:
                    raise ValueError("Invalid admission probability")
                peak = max(peak, score)
                active = taker.turn_open
                events = taker.step(end_time(i + CHUNK), score, CHUNK / RATE, False)
                opens += int(not active and taker.turn_open)
                for event in events:
                    if event.kind == "endpoint":
                        a, b = int(event.start * RATE), int(event.end * RATE)
                        endpoints += 1
                        crossing += int(a < start)
                        exact += int(all_zero(samples[a:b]))
            observed.append({
                "id": row["id"], "kind": row["kind"], "opens": opens, "endpoints": endpoints,
                "exact_zero_endpoints": exact, "cross_boundary_endpoints": crossing,
                "carried": carried, "peak_probability": peak,
            })
    return observed


def prefetch(adapter, recognizer, arm, audio):
    raw, asr = route(recognizer, arm)
    capture = TurnCapture(adapter)
    end = end_time(len(audio))
    try:
        accepted = asr.prefetch(0.0, end, audio)
        if accepted:
            raw._pending[2].result(timeout=6)
        capture.advance(0.0, end_time(CHUNK), lambda a, b: audio[:CHUNK])
        handle = capture._turn
        result = asr.recognition(0.0, end, audio, capture=capture)
        retired = capture._turn is None
        capture.reset()
        trace = drain(handle)
        repeated = asr.recognize(0.0, end, audio)
        return {
            "accepted": accepted, "hits": raw.prefetch_hits, "calls": raw.calls, "cache": raw.cache_hits,
            "output": record(result), "guard_retired": retired, "status": trace["status"],
            "repeat_equal": repeated == (result.text, list(result.words)),
            "pending": raw._pending is not None, "error": trace["error"], "draining": trace["draining"],
        }
    finally:
        capture.reset()
        asr.close()


def revision(recognizer, arm, initial, corrected):
    if len(initial) != len(corrected):
        raise ValueError("Revision duration changed")
    raw, asr = route(recognizer, arm)
    end = end_time(len(initial))
    try:
        accepted = asr.prefetch(0.0, end, initial)
        if accepted:
            raw._pending[2].result(timeout=6)
        result = asr.recognition(0.0, end, corrected)
        return {
            "accepted": accepted, "hits": raw.prefetch_hits, "calls": raw.calls,
            "pending": raw._pending is not None, "output": record(result),
        }
    finally:
        asr.close()


def cancel_stream(adapter, audio):
    capture = TurnCapture(adapter)
    capture.advance(0.0, end_time(CHUNK), lambda a, b: audio[:CHUNK])
    handle = capture._turn
    capture.reset()
    declined = capture.resolve(0.0, end_time(len(audio)), audio) is None
    trace = drain(handle)
    return {
        "declined": declined, "status": trace["status"], "error": trace["error"],
        "draining": trace["draining"], "retirements": len(capture.turns),
    }


def in_flight(signal, silence):
    started, release = Event(), Event()

    class Delayed:
        calls = 0

        def words(self, audio):
            self.calls += 1
            if self.calls == 1:
                started.set()
                if not release.wait(timeout=3):
                    raise TimeoutError("Late speculation")
                return [("obsolete", 0.0, 0.1)]
            return [("current", 0.0, 0.1)]

    recognizer = Delayed()
    raw, asr = route(recognizer, "zero")
    end = end_time(len(silence))
    try:
        if not asr.prefetch(0.0, end, signal) or not started.wait(3):
            raise RuntimeError("Missing in-flight work")
        pending = raw._pending[2]
        empty = asr.recognition(0.0, end, silence)
        detached = pending.running() and raw._pending is None
        release.set()
        pending.result(timeout=3)
        current = asr.recognition(0.0, end, signal)
        return {
            "detached": detached, "empty": not empty.text and not empty.words,
            "fresh": current.text == "current" and recognizer.calls == 2,
            "hits": raw.prefetch_hits, "cache": raw.cache_hits,
        }
    finally:
        release.set()
        asr.close()


def probes(adapter, recognizer, arm, rows, waves):
    clips = {k: waves[next(r["id"] for r in rows if r["kind"] == k and r["index"] == i)]
             for k, i in (("zero", 0), ("lsb", 0), ("word", 0), ("quiet", 4))}
    zero, signal = clips["zero"], clips["lsb"]
    return {
        "cancel": cancel_stream(adapter, clips["word"]),
        "prefetch": {kind: prefetch(adapter, recognizer, arm, wave) for kind, wave in clips.items()},
        "zero_to_signal": revision(recognizer, arm, zero, signal),
        "signal_to_zero": revision(recognizer, arm, signal, zero),
        "in_flight": in_flight(signal, zero) if arm == "zero" else None,
    }
