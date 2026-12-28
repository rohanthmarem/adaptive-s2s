from __future__ import annotations

import hashlib
import json
import os
import resource
from threading import Event
from time import perf_counter_ns, process_time_ns

import decode_live_asr_metrics as metrics
import decode_live_asr_panel as panel
import numpy as np
import torch
from decode_live_asr_models import MoonshineTurn

from inkling_duplex.live import SharedASR
from inkling_duplex.speech import RecognizedSpeech, SileroStream, StaticTurnEnd
from inkling_duplex.streaming_asr import StreamingAdapter
from inkling_duplex.turn_capture import TurnCapture
from inkling_duplex.turns import TurnSettings, TurnTaker

from .. import diagnostics
from ..efficient import native, thread_count
from ..zero import session
from ..zero import worker as previous
from . import cohort
from .plan import PREFIX, source
from .schedule import PACKET, PAUSE, RATE, Schedule, ScheduledEngine

FRAME = PACKET / RATE


class MeasuredTurn(MoonshineTurn):
    def __init__(self, record):
        self.record = record
        super().__init__(record)

    def push(self, audio16):
        self.record.digest.update(audio16)
        super().push(audio16)

    def finish(self):
        self.record.stopping = True
        return super().finish()


class Record:
    def __init__(self, engine, arm, first):
        self.clock = Schedule() if arm == "cadence" else None
        self.engine = ScheduledEngine(engine, self.clock) if self.clock else engine
        self.first = first
        self.native = self.handle = None
        self.digest = hashlib.sha256()
        self.passes = []
        self.stopping = False
        self.errors = self.resumed = self.quiet = self.last_resume = 0

    def create_stream(self, *, update_interval):
        stream = self.engine.create_stream(update_interval=update_interval)
        self.native = stream.stream if self.clock else stream
        call = self.native.update_transcription

        def update(*args, **kwargs):
            try:
                result = call(*args, **kwargs)
                self.passes.append((self.stopping, " ".join(line.text or "" for line in result.lines)))
                return result
            except Exception:
                self.errors += 1
                raise

        self.native.update_transcription = update
        return stream

    def publish(self, stop, taker, t):
        quiet = round((t - taker.last_voice) / FRAME)
        if self.quiet >= PAUSE and not quiet:
            self.resumed += 1
            self.last_resume = stop - self.first
        self.quiet = quiet
        if self.clock:
            self.clock.observe(stop - self.first, round(taker.voiced / FRAME), quiet)

    def receipt(self, audio, trace):
        if self.native is not None:
            del self.native.update_transcription
        consumed = trace["consumed"]
        ordered = self.digest.hexdigest() == source.sha(audio[self.first:self.first + consumed].tobytes())
        actions = self.clock.executed if self.clock else []
        pauses = [p for p in actions if p.refresh == "pause"]
        revisions = 0
        earlier = []
        for _, text in self.passes:
            words = metrics.tokens(text)
            revisions += int(words[:len(earlier)] != earlier)
            earlier = words
        partials = sum(not final for final, _ in self.passes)
        return {
            "trace": trace, "ordered": ordered, "partials": partials, "revisions": revisions,
            "final_updates": len(self.passes) - partials, "native_errors": self.errors,
            "pause_updates": len(pauses), "resumed_after_update": sum(p.observed < self.last_resume for p in pauses),
            "pause_resumes": self.resumed, "schedule_matches": self.clock is None or len(actions) == partials,
            "partial_digest": panel.signature([text for final, text in self.passes if not final]),
        }


class MeasuredDecoder:
    def __init__(self, decoder):
        self.decoder = decoder
        self.current = None

    def begin(self):
        return MeasuredTurn(self.current)

    def close(self):
        self.decoder.close()


def scoring(row, turns):
    pieces, intervals = [], []
    invalid = 0
    for turn, speech in turns:
        pieces.append(speech.text)
        start = turn["first"] / RATE
        prev = 0.0
        for word, a, b in speech.words:
            if not prev <= a < b <= (turn["stop"] - turn["first"] + 0.5) / RATE:
                invalid += 1
            prev = b
            intervals.append((word, start + a, start + b))
    text = " ".join(pieces)
    if metrics.tokens(text) != [token for w, _, _ in intervals for token in metrics.tokens(w)]:
        invalid += 1
        intervals.clear()
    speech = RecognizedSpeech(text, tuple(intervals))
    counts, edits = diagnostics.score(row, speech)
    positions = diagnostics.reference_positions(row, speech)
    diagnostics.verify_positions(counts, positions)
    return {
        "counts": counts | edits, "positions": positions, "invalid_words": invalid,
        "text_sha256": panel.signature(pieces), "timing_sha256": panel.signature([(a, b) for _, a, b in intervals]),
    }


def measured(adapter, decoder, recognizer, voice, arm, row, audio):
    voice.reset()
    turn_end = StaticTurnEnd()

    def span(a, b):
        return audio[int(a * RATE):int(b * RATE)]

    taker = TurnTaker(
        TurnSettings(end_silence_s=0.608, speculate=False), lambda a, b: "",
        lambda a, b: turn_end.probability(span(a, b)),
    )
    asr = SharedASR(recognizer, numeric_spacing=False)
    capture = TurnCapture(adapter)
    waiter = Event()
    active = None
    completed, abandoned, decisions = [], [], []
    callback, arrivals, blocking = [], [], []
    cpu = process_time_ns()
    origin = perf_counter_ns()
    try:
        for stop in range(PACKET, len(audio) + 1, PACKET):
            due = origin + stop * 10**9 // RATE
            delay = due - perf_counter_ns()
            if delay > 0:
                waiter.wait(delay / 1e9)
            began = perf_counter_ns()
            t = session.end_time(stop)
            p = float(voice.feed(audio[stop - PACKET:stop]))
            events = taker.step(t, p, FRAME, False)
            if not 0 <= p <= 1 or len(events) > 1 or (events and events[0].kind != "endpoint"):
                raise ValueError("Unexpected endpoint controller")
            decisions.append((p, taker.turn_open, taker.last_voice, bool(events)))
            if taker.turn_open or events:
                first = int(taker.turn_start * RATE)
                if active is None:
                    active = decoder.current = Record(decoder.decoder.engine, arm, first)
                if active.first != first:
                    raise ValueError("Unexpected capture reset")
                active.publish(stop, taker, t)
            if taker.turn_open:
                capture.advance(taker.turn_start, t, span)
                if active.handle is None:
                    active.handle = capture._turn
            entry = perf_counter_ns()
            if events:
                event = events[0]
                calls = recognizer.words_calls, recognizer.repeats
                result = asr.recognition(event.start, event.end, span(event.start, event.end), capture=capture)
                returned = perf_counter_ns()
                retired = capture._turn is None
                capture.reset()
                trace = session.drain(active.handle)
                drained = perf_counter_ns()
                turn = {
                    "first": first, "stop": stop, "last_voice": round(taker.last_voice * RATE),
                    "retired": retired, "output": session.record(result), "lexical": len(metrics.tokens(result.text)),
                    "fallback": recognizer.words_calls - calls[0], "repeat": recognizer.repeats - calls[1],
                    "ms": {
                        "endpoint": (returned - due) / 1e6, "recognition": (returned - entry) / 1e6,
                        "last_voice": (returned - origin) / 1e6 - taker.last_voice * 1000,
                        "last_word": (returned - origin) / 1e6 - row["words"][-1][2] * 1000 / RATE,
                        "drain": (drained - returned) / 1e6, "queue": (began - due) / 1e6,
                    },
                    **active.receipt(audio, trace),
                }
                completed.append((turn, result))
                active = decoder.current = None
            elif not taker.turn_open and active:
                capture.reset()
                abandoned.append(active.receipt(audio, session.drain(active.handle)))
                active = decoder.current = None
            callback.append((entry - began) / 1e6)
            blocking.append((perf_counter_ns() - began) / 1e6)
            arrivals.append((began - due) / 1e6)
        unfinished = active is not None
        if active:
            capture.reset()
            abandoned.append(active.receipt(audio, session.drain(active.handle)))
            decoder.current = None
    finally:
        capture.reset()
        asr.close()
    wall = (perf_counter_ns() - origin) / 1e6
    cpu = (process_time_ns() - cpu) / 1e6
    return {
        "id": row["id"], "kind": row["kind"], "samples": len(audio), "pcm": row["pcm"],
        "endpoints": [turn for turn, _ in completed], "abandoned": abandoned, "unfinished": unfinished,
        "silero": panel.signature(decisions), "calls": asr.calls, "cache": asr.cache_hits,
        "callback": callback, "blocking": blocking, "arrival": arrivals, "threads": thread_count.threads(),
        "cpu": cpu, "wall": wall, **scoring(row, completed),
    }


def observe(destination, block, arm, whisper):
    origin = int(os.environ[PREFIX + "ORIGIN"])
    rows = [r for r in cohort.load()[0] if r["block"] == block]
    waves = {
        row["id"]: np.fromfile(cohort.HOME / (row["id"] + ".pcm"), dtype="<i2").astype(np.float32) / 32768.0
        for row in rows
    }
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = native.select("stock", previous.assets.API)
    model = previous.StreamingASR.load()
    adapter = StreamingAdapter(model)
    recognizer = session.Whisper(whisper)
    voice = SileroStream()
    loaded = perf_counter_ns()
    journal = destination.with_suffix(".jsonl")
    output = []
    try:
        status = previous.warm(adapter, recognizer, voice)
        decoder = model.decoder = MeasuredDecoder(model.decoder)
        ready = perf_counter_ns()
        startup = {
            "created_ms": (loaded - origin) / 1e6, "ready_ms": (ready - origin) / 1e6,
            "warmup_ms": (ready - loaded) / 1e6, "warmup": status,
            "cpu_ms": process_time_ns() / 1e6, "threads": thread_count.threads(),
        }
        with journal.open("x") as f:
            for row in rows:
                result = measured(adapter, decoder, recognizer, voice, arm, row, waves[row["id"]])
                f.write(json.dumps(result, allow_nan=False) + "\n")
                f.flush()
                output.append(result)
        startup["threads_after"] = thread_count.threads()
    finally:
        adapter.close()
    return {
        "block": block, "arm": arm, "startup": startup, "runtime": native.loaded("stock", root),
        "primary": output, "journal_sha256": source.digest(journal), "adapter": adapter.counts,
        "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "process_cpu_ms": process_time_ns() / 1e6,
        "process_wall_ms": (perf_counter_ns() - origin) / 1e6,
    }
