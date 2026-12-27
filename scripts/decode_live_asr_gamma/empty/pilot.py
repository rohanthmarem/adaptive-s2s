from __future__ import annotations

import json
import os
import resource
from time import perf_counter_ns, process_time_ns

import decode_live_asr_metrics as metrics
import decode_live_asr_panel as panel
import numpy as np
from decode_word_note_align import match

from inkling_duplex.speech import SileroStream, WhisperWordRecognizer
from inkling_duplex.streaming_asr import StreamingAdapter

from .. import diagnostics
from ..cpu import capture
from ..efficient import native, thread_count
from . import repair
from .design import KEY, PRIVATE, RATE, source


def score(reference, text):
    a, b = metrics.tokens(reference), metrics.tokens(text or "")
    details = diagnostics.edits(a, b)
    counts = {
        "ref": len(a), "hyp": len(b), "edits": match(a, b).distance,
    }
    diagnostics.verify_edits(counts, details)
    return counts | details


class Whisper(WhisperWordRecognizer):
    def __init__(self):
        super().__init__(model_name="base.en", align_ctc=False)
        self.calls = self.repeats = 0

    def words(self, audio16):
        self.calls += 1
        return super().words(audio16)

    def transcribe(self, audio16):
        self.repeats += 1
        return super().transcribe(audio16)


class Endpoint:
    def __init__(self, adapter, fallback):
        self.adapter = adapter
        self.fallback = fallback
        self.turn = self.delivered = self.native = self.shared = None

    def begin(self, start):
        if self.fallback is not None:
            from inkling_duplex.live import SharedASR

            self.shared = SharedASR(self.fallback, numeric_spacing=False)
        self.turn = self.adapter.begin(start)
        return self

    def push(self, first, samples):
        return self.turn.push(first, samples)

    def resolve(self, start, end, audio):
        if start or end != len(audio) / RATE:
            raise ValueError("Changed endpoint")
        self.native = self.turn.stop(len(audio), audio)
        return self.native

    def stop(self, end, audio):
        if end != len(audio):
            raise ValueError("Changed waveform duration")
        if self.shared is None:
            self.delivered = self.resolve(0.0, end / RATE, audio)
        else:
            self.delivered = self.shared.recognition(0.0, end / RATE, audio, capture=self)
        return self.delivered

    def metrics(self):
        return self.turn.metrics()

    def cancel(self):
        self.turn.cancel()
        if self.shared is not None:
            self.shared.close()


def measure(adapter, meter, decoder, fallback, target, audio):
    endpoint = Endpoint(adapter, fallback)
    before = (fallback.calls, fallback.repeats) if fallback is not None else (0, 0)
    timed = capture.measure(endpoint, meter, audio)
    calls = fallback.calls - before[0] if fallback is not None else 0
    repeats = fallback.repeats - before[1] if fallback is not None else 0
    if endpoint.shared is not None and (
        endpoint.shared.calls != calls or calls != int(endpoint.native is None)
        or endpoint.shared.cache_hits or endpoint.shared.prefetches
    ):
        raise ValueError("Unexpected fallback path")
    delivered = endpoint.delivered.text if endpoint.delivered is not None else ""
    raw = meter.next_turn.finished_text
    return {
        "id": target["id"], **timed, "decoder": decoder.record, "threads": thread_count.threads(),
        "fallback": calls, "fallback_repeat": repeats, "score": score(target["ref"], delivered),
        "raw_score": score(target["ref"], raw),
        "native_digest": panel.signature([endpoint.native.text, endpoint.native.words]) if endpoint.native else None,
    }


def worker(cohort, action, block, arm, destination):
    launch = int(os.environ[KEY + "ORIGIN"])
    home = PRIVATE / cohort / "prepare"
    rows = [r for r in source.read(home / "panel.json") if r["block"] == block]
    root = native.select("stock", panel.assets.API)
    model = capture.build("control")
    voice = SileroStream() if arm == "repair" else None
    decoder = repair.Decoder(model.decoder, voice, panel.signature)
    model.decoder = decoder
    meter = capture.Meter(model)
    adapter = StreamingAdapter(meter, timeout_s=1.0)
    fallback = None
    journal = destination.with_suffix(".jsonl")
    observations = []
    try:
        if action == "fallback":
            from inkling_duplex.live import SharedASR

            fallback = Whisper()
            SharedASR(fallback).close()
        loaded = perf_counter_ns()
        silence = np.zeros(RATE, dtype=np.float32)
        warm = capture.measure(adapter, meter, silence, paced=False)
        if warm["status"] in {"decoder_error", "backend_failed", "timeout"}:
            raise RuntimeError("Warmup failed")
        if fallback is not None:
            fallback.words(silence)
        startup = {
            "load_ms": (loaded - launch) / 1e6, "ready_ms": (perf_counter_ns() - launch) / 1e6,
            "cpu_ms": process_time_ns() / 1e6, "threads": thread_count.threads(),
        }
        with journal.open("x") as f:
            for row in rows:
                data = (home / (row["id"] + ".f32")).read_bytes()
                if len(data) != 4 * row["samples"] or source.sha(data) != row["pcm"]:
                    raise ValueError("Changed observation")
                audio = np.frombuffer(data, dtype="<f4")
                result = measure(adapter, meter, decoder, fallback, row, audio)
                f.write(json.dumps(result, allow_nan=False) + "\n")
                f.flush()
                observations.append(result)
        startup["threads_after"] = thread_count.threads()
    finally:
        adapter.close()
    return {
        "startup": startup, "rows": observations, "warmup": warm["status"],
        "adapter_counts": adapter.counts, "runtime": native.loaded("stock", root),
        "journal": source.digest(journal), "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "process_cpu_ms": process_time_ns() / 1e6,
    }
