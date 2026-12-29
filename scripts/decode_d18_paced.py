from __future__ import annotations

import resource
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple
from threading import Event
from time import perf_counter_ns, process_time_ns

from scripts.decode_d18_capture import Clock, FRAME, Trace
from scripts.decode_d18_pilot_guard import require
from scripts.decode_d18_projection import Projector
from scripts.decode_d18_shadow_contract import digest

RATE = 16000


class Pace:
    def __init__(self, signal, now=perf_counter_ns, wait=None):
        require(len(signal) > 0 and len(signal) % FRAME == 0, "packet_count")
        self.signal, self.now, self.wait = signal, now, wait or Event().wait
        self.start = now()
        self.cursor = 0

    def ms(self):
        return (self.now() - self.start) / 1e6

    def advance(self):
        stop = self.cursor + FRAME
        require(stop <= len(self.signal), "extra_packet")
        due = stop * 1_000_000_000 // RATE
        delay = self.start + due - self.now()
        if delay > 0:
            self.wait(delay / 1e9)
        require(self.now() >= self.start + due, "early_packet")
        packet = self.signal[self.cursor:stop]
        self.cursor = stop
        return stop, due / 1e6, packet

    def span(self, start, end):
        first, stop = int(start * RATE), int(end * RATE)
        require(0 <= first < stop <= self.cursor, "future_audio")
        return self.signal[first:stop]


def skipped(trace, reason):
    if reason != "abstain":
        return None
    if trace.future is not None:
        return "invalid_partial_input"
    automatic = [key for _, stopping, key in trace.updates if not stopping]
    if not automatic:
        return "no_automatic_update"
    return "blank_latest" if automatic[-1] == digest("") else "unsealed"


def finalize(trace, event, capture, asr, drain, project, queue):
    began = trace.now()
    calls = asr.calls
    speech = asr.recognition(event.start, event.end, trace.wave, capture=capture)
    returned = trace.now()
    require(capture._turn is None and asr.calls - calls in (0, 1), "asr_calls")
    fallback = asr.calls != calls
    capture.reset()
    metrics = drain(trace.handle)
    drained = trace.now()
    require(not metrics["error"] and (metrics["status"] == "ok") != fallback, "streaming_error")
    require(metrics["received"] == len(trace.wave) and metrics["consumed"] <= metrics["received"], "endpoint_size")
    projection = ready = None
    if not fallback:
        require(metrics["consumed"] == metrics["received"] and speech.text, "streaming_incomplete")
        output, origin = project.source.take(trace.wave, speech.text)
        require(origin == "stream", "encoder_replay")
        projection = project(trace.request(speech.text), trace.wave, output)
        if projection is not None:
            ready = trace.now()
    committing = trace.now()
    credit = trace.settle(projection, returned, fallback=fallback)
    done = trace.now()
    require(credit.reason != "invalid_study", "capture_contract")
    reference = digest((astuple(trace.snapshot()), speech.text, speech.words, speech.joined, speech.segment))
    return {
        "reference": reference, "status": metrics["status"], "fallback": fallback,
        "partials": digest(trace.updates), "updates": trace.update_counts(),
        "projection": digest(projection.fields) if projection is not None else None,
        "abstention": "invalid_input" if projection is None and not fallback else None,
        "due": trace.due, "asr": returned, "ready": ready,
        "trigger": trace.trigger_ms, "flush_enter": trace.flush_ms, "candidate": trace.ready_ms,
        "submitted": int(trace.future is not None), "reason": credit.reason, "skip": skipped(trace, credit.reason),
        "ms": {
            "queue": queue, "recognition": returned - began, "drain": drained - returned,
            "flush": metrics["seconds"]["flush"] * 1000, "align": metrics["seconds"]["align"] * 1000,
            "projection": ready - drained if ready is not None else None, "settle": done - committing,
        },
    }


def abandon(trace, capture, drain):
    trace.revoke()
    capture.reset()
    metrics = drain(trace.handle)
    require(not metrics["error"] and trace.future is None, "cancelled_worker")
    return trace.start, metrics["received"], metrics["status"], trace.updates


def measured(row, audio, block, arm, voice, adapter, recognizer, clock, pool, project):
    from inkling_duplex.live import SharedASR
    from inkling_duplex.speech import StaticTurnEnd
    from inkling_duplex.turn_capture import TurnCapture
    from inkling_duplex.turns import TurnSettings, TurnTaker
    from scripts.decode_live_asr_gamma.zero.session import drain, end_time

    voice.reset()
    turn_end = StaticTurnEnd()
    capture = TurnCapture(adapter)
    asr = SharedASR(recognizer, numeric_spacing=False)
    turns, cancelled, decisions, arrivals, blocking = [], [], [], [], []
    active = None
    settings = TurnSettings(end_silence_s=0.608, speculate=False)
    taker = TurnTaker(settings, lambda a, b: "", lambda a, b: turn_end.probability(pace.span(a, b)))
    cpu = process_time_ns()
    pace = Pace(audio)
    try:
        while pace.cursor < len(audio):
            stop, due, frame = pace.advance()
            began = pace.ms()
            arrivals.append(began - due)
            t = end_time(stop)
            p = float(voice.feed(frame))
            events = taker.step(t, p, FRAME / RATE, False)
            require(0 <= p <= 1 and len(events) <= 1 and (not events or events[0].kind == "endpoint"), "turn_event")
            decisions.append((p, taker.turn_open, taker.last_voice, bool(events)))
            if taker.turn_open:
                first = int(taker.turn_start * RATE)
                if active is None:
                    active = clock.current = Trace(
                        row["id"], len(turns) + len(cancelled) + 1, first,
                        arm == "tap" and not turns, project, pool, pace.ms,
                    )
                require(first == active.start, "resumed_capture")
                capture.advance(taker.turn_start, t, pace.span)
                if active.handle is None:
                    active.handle = capture._turn
                require(active.handle is not None and active.handle is capture._turn, "capture_lost")
            elif events:
                event = events[0]
                require(active is not None and int(event.start * RATE) == active.start and int(event.end * RATE) == stop,
                        "unexpected_endpoint")
                last = round(taker.last_voice * RATE)
                require(stop - last == 19 * FRAME, "quiet_frames")
                wave = pace.span(event.start, event.end).copy()
                wave.flags.writeable = False
                active.endpoint(capture._turn, wave, stop, last, due)
                turns.append(finalize(active, event, capture, asr, drain, project, began - due))
                active = clock.current = None
            elif active is not None:
                cancelled.append(abandon(active, capture, drain))
                active = clock.current = None
            blocking.append(pace.ms() - began)
        unfinished = active is not None
        abandoned = len(cancelled)
        if unfinished:
            cancelled.append(abandon(active, capture, drain))
            active = clock.current = None
    finally:
        if active is not None:
            active.revoke()
        capture.reset()
        asr.close()
    wall = pace.ms()
    cpu = (process_time_ns() - cpu) / 1e6
    require(not asr.prefetches and not asr.cache_hits and asr.calls == sum(t["fallback"] for t in turns), "extra_asr")
    return {
        "id": row["id"], "site": row["site"], "kind": row["kind"], "block": block,
        "reference": digest((decisions, cancelled, asr.calls)), "packets": len(decisions),
        "turns": turns, "abandoned": abandoned, "unfinished": unfinished, "arrival": arrivals,
        "blocking": blocking, "drops": len(audio) // FRAME - len(decisions), "cpu_ms": cpu, "wall_ms": wall,
    }


def warmup(adapter, recognizer, voice, project, clock):
    import numpy as np

    from scripts.decode_live_asr_gamma.zero.worker import warm

    clock.current = Trace("warmup", 0, 0, False, None, None, lambda: perf_counter_ns() / 1e6)
    status = warm(adapter, recognizer, voice)
    wave = np.full(12800, 0.001, dtype=np.float32)
    output = project.source.runtime.stream()
    output.push(wave)
    clock.current.endpoint(None, wave, len(wave), 3072, 800)
    proof = project(clock.current.request("Hello."), wave, output)
    require(proof is not None, "warmup_projection")
    clock.current = None
    return status, digest(proof.fields)


def measure(study, block, arm, rows, whisper, origin, emit):
    import decode_live_asr_assets as assets
    import numpy as np
    import torch

    from inkling_duplex.speech import SileroStream
    from inkling_duplex.streaming_asr import StreamingAdapter
    from scripts.decode_live_asr_gamma.efficient import native, thread_count
    from scripts.decode_live_asr_gamma.pipeline import StreamingASR
    from scripts.decode_live_asr_gamma.zero.session import Whisper

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = native.select("stock", assets.API)
    project = Projector(study["execution"])
    clock = Clock(project.source.attach(StreamingASR.load()))
    adapter = StreamingAdapter(clock)
    try:
        recognizer = Whisper(whisper)
        voice = SileroStream()
        loaded = perf_counter_ns()
        status, proof = warmup(adapter, recognizer, voice, project, clock)
        ready = perf_counter_ns()
        cold = {
            "loaded_ms": (loaded - origin) / 1e6, "ready_ms": (ready - origin) / 1e6,
            "warmup_ms": (ready - loaded) / 1e6, "warmup_status": status, "warmup_proof": proof,
            "cpu_ms": process_time_ns() / 1e6, "threads": thread_count.threads(),
        }
        emit("startup", cold)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="input-shadow") as pool:
            for row, raw in rows:
                audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                require(audio.dtype == np.float32 and len(audio) == row["stop"] - row["start"], "wave")
                data = measured(row, audio, block, arm, voice, adapter, recognizer, clock, pool, project)
                emit("window", data)
        require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "thread_policy")
        cold["threads_after"] = thread_count.threads()
    finally:
        adapter.close()
    return {
        "windows": len(rows), "threads_after": cold["threads_after"], "runtime": digest(native.loaded("stock", root)),
        "adapter": adapter.counts, "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
