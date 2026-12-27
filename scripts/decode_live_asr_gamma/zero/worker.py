from __future__ import annotations

import json
import os
import resource
from time import perf_counter_ns, process_time_ns

import decode_live_asr_assets as assets
import numpy as np
import torch

from inkling_duplex.speech import SileroStream
from inkling_duplex.streaming_asr import StreamingAdapter

from ..efficient import native, thread_count
from ..pipeline import StreamingASR
from . import cohort, session
from .guard import all_zero
from .plan import PREFIX, RATE, source


def load(rows):
    waves = {}
    for row in rows:
        data = (cohort.HOME / (row["id"] + ".f32")).read_bytes()
        if source.sha(data) != row["pcm"] or len(data) != row["samples"] * 4:
            raise ValueError("Unexpected signal bytes")
        audio = np.frombuffer(data, dtype="<f4")
        if not np.isfinite(audio).all() or all_zero(audio) != (row["kind"] == "zero"):
            raise ValueError("Invalid PCM or guard population")
        waves[row["id"]] = audio
    return waves


def warm(adapter, recognizer, voice):
    silence = np.zeros(RATE, np.float32)
    voice.feed(silence[:512])
    first = adapter.begin(0)
    if not first.push(0, silence):
        raise RuntimeError("Streaming warmup refused audio")
    first.stop(len(silence), silence)
    trace = session.drain(first)
    if trace["status"] not in ("ok", "empty") or trace["error"]:
        raise RuntimeError("Streaming warmup failure")
    recognizer.words(silence)
    return trace["status"]


def observe(destination, block, arm, whisper):
    origin = int(os.environ[PREFIX + "ORIGIN"])
    rows = [row for row in source.read(cohort.PANEL) if row["block"] == block]
    waves = load(rows)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = native.select("stock", assets.API)
    model = StreamingASR.load()
    adapter = StreamingAdapter(model)
    recognizer = session.Whisper(whisper)
    voice = SileroStream()
    loaded = perf_counter_ns()
    output = []
    journal = destination.with_suffix(".jsonl")
    try:
        status = warm(adapter, recognizer, voice)
        startup = {
            "created_ms": (loaded - origin) / 1e6, "ready_ms": (perf_counter_ns() - origin) / 1e6,
            "cpu_ms": process_time_ns() / 1e6, "threads": thread_count.threads(), "warmup": status,
        }
        with journal.open("x") as f:
            for row in rows:
                result = session.measured(adapter, recognizer, arm, row, waves[row["id"]])
                f.write(json.dumps(result, allow_nan=False) + "\n")
                f.flush()
                output.append(result)
        counts = adapter.counts
        probe_start = perf_counter_ns(), process_time_ns()
        checks = session.probes(adapter, recognizer, arm, rows, waves)
        checks["wall_ms"] = (perf_counter_ns() - probe_start[0]) / 1e6
        checks["cpu_ms"] = (process_time_ns() - probe_start[1]) / 1e6
        admit_start = perf_counter_ns(), process_time_ns()
        admission = {
            mode: session.admitted(voice, rows, waves, mode == "continuous")
            for mode in ("isolated", "continuous")
        }
        admission["wall_ms"] = (perf_counter_ns() - admit_start[0]) / 1e6
        admission["cpu_ms"] = (process_time_ns() - admit_start[1]) / 1e6
        startup["threads_after"] = thread_count.threads()
    finally:
        adapter.close()
    return {
        "block": block, "arm": arm, "startup": startup, "adapter_counts_through_primary": counts,
        "journal_sha256": source.digest(journal), "primary": output, "checks": checks,
        "admission": admission, "runtime": native.loaded("stock", root),
        "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "process_cpu_ms": process_time_ns() / 1e6,
    }
