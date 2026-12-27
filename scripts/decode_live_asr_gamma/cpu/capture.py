from __future__ import annotations

import os
import resource
import subprocess
from pathlib import Path
from threading import Event
from time import perf_counter_ns, process_time_ns

import decode_live_asr_panel as panel
import decode_live_asr_study as first
import numpy as np
from spoken_reasoning import write_json

from inkling_duplex.speech import INPUT_RATE, VAD_FRAME
from inkling_duplex.streaming_asr import StreamingAdapter

from .. import observe
from ..pipeline import Moonshine, StreamingASR, TickAlignment
from . import design as d

FRAME_NS = VAD_FRAME * 10**9 // INPUT_RATE


def build(arm):
    if not d.ARMS[arm]["defer"]:
        return observe.build(d.BASE)

    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.word_focus import encoder_digest

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    bundle = Path("out/encoder_v6/gamma232")
    head = TickAlignment.load(Path("out/encoder_v6/alignment/fit_gamma232/ami.npz"), encoder_digest(bundle))
    runtime = AffectRuntime.load(bundle)
    options = {
        "ort_providers": "CPU",
        "word_timestamps": False,
        "vad_threshold": 0.0,
        "decode_incomplete_lines": "false",
    }
    return StreamingASR(Moonshine(True, options), runtime, head)


class PushClock:
    def __init__(self, model):
        self.model = model
        self.released = Event()
        self.finished_text = None
        self.frames = self.samples = self.slow = self.backlog = self.last = self.wait = 0
        self.status = None
        self.origin = 0
        self.stream = None

    def begin(self):
        try:
            self.stream = self.model.begin()
        except Exception:
            self.released.set()
            raise
        return self

    def push(self, pcm):
        start = perf_counter_ns()
        self.stream.push(pcm)
        stop = perf_counter_ns()
        self.samples += len(pcm)
        self.frames += 1
        self.slow += int(stop - start > FRAME_NS)
        self.last = stop - self.origin - self.samples * 10**9 // INPUT_RATE
        self.wait = max(self.wait, self.last - (stop - start))
        self.backlog = max(self.backlog, self.last)

    def finish_text(self):
        self.finished_text = self.stream.finish_text()
        return self.finished_text

    def finish(self):
        final = self.stream.finish()
        self.status = final.status
        return final

    def cancel(self):
        try:
            self.stream.cancel()
        finally:
            self.released.set()


class Meter:
    def __init__(self, model):
        self.model = model
        self.next_turn = None

    def begin(self):
        return self.next_turn.begin()

    def close(self):
        self.model.close()


def milliseconds(ns):
    return round(ns / 1e6, 6)


def measure(adapter, meter, pcm, *, paced=True):
    if not len(pcm):
        raise ValueError("Expected nonempty audio")
    trace = PushClock(meter.model)
    meter.next_turn = trace
    timer = Event()
    late = longest = accepted = 0
    cpu = process_time_ns()
    t = trace.origin = perf_counter_ns()
    stream = adapter.begin(0)
    try:
        for i in range(0, len(pcm), VAD_FRAME):
            frame = pcm[i : i + VAD_FRAME]
            arrival = t + (i + len(frame)) * 10**9 // INPUT_RATE
            wait = arrival - perf_counter_ns()
            if paced and wait > 0:
                timer.wait(wait / 1e9)
            start = perf_counter_ns()
            accepted += int(stream.push(i, frame))
            end = perf_counter_ns()
            late = max(late, start - arrival)
            longest = max(longest, end - start)
        speech = stream.stop(len(pcm), pcm)
        returned = perf_counter_ns()
        info = stream.metrics()
        if info["draining"]:
            released = trace.released.wait(4)
            info = stream.metrics()
            if not released and info["draining"]:
                raise TimeoutError("Decoder did not drain after decline")
        done = perf_counter_ns()
        cpu = process_time_ns() - cpu
    finally:
        stream.cancel()
    cost = info["seconds"]
    text = speech.text if speech else None
    return {
        "status": info["status"],
        "error": info["error"],
        "native_status": trace.status,
        "text_digest": panel.signature(text) if text is not None else None,
        "output_digest": panel.signature([text, speech.words]) if speech else None,
        "raw_text_digest": panel.signature(trace.finished_text) if trace.finished_text is not None else None,
        "samples": len(pcm),
        "accepted": accepted,
        "consumed": trace.samples,
        "frames": trace.frames,
        "peak_pending_samples": info["peak_pending_samples"],
        "stalls": trace.slow,
        "ms": {
            "ready": milliseconds(returned - arrival),
            "wall": milliseconds(returned - t),
            "cpu": milliseconds(cpu),
            "backlog": milliseconds(trace.backlog),
            "wait": milliseconds(trace.wait),
            "last_push_lag": milliseconds(max(0, trace.last)),
            "callback": milliseconds(longest),
            "delivery_lag": milliseconds(late),
            "after_decision": milliseconds(done - returned),
            "service": round(1000 * sum(cost[k] for k in ("begin", "push", "flush", "align")), 6),
            **{k: round(1000 * v, 6) for k, v in cost.items()},
        },
    }


def threads():
    lines = subprocess.run(
        ["/bin/ps", "-M", "-p", str(os.getpid())],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=3,
        check=True,
        text=True,
    ).stdout.splitlines()
    return len(lines) - 1


def worker(block, arm):
    if os.environ.get(first.PREFIX + "PARENT") != str(os.getppid()) or os.getpgrp() != os.getpid():
        raise SystemExit("Expected isolated CPU pilot process")
    first.slot_end()
    if (
        os.environ.get(d.SINGLE) != ("1" if d.ARMS[arm]["single"] else None)
        or any(os.environ.get(key) != "1" for key in first.THREAD_LIMITS)
        or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.getpriority(os.PRIO_PROCESS, 0) < d.policy.LIMITS["nice"]
    ):
        raise SystemExit("Unexpected pilot environment")
    launched = int(os.environ[first.PREFIX + "ORIGIN"])
    meter = Meter(build(arm))
    adapter = StreamingAdapter(meter)
    rows = []
    try:
        loaded = perf_counter_ns()
        silence = measure(adapter, meter, np.zeros(INPUT_RATE, dtype=np.float32), paced=False)
        if silence["status"] in {"decoder_error", "backend_failed", "timeout"}:
            raise ValueError("Pilot warmup failed")
        ready = perf_counter_ns()
        startup = {
            "load_ms": milliseconds(loaded - launched),
            "ready_ms": milliseconds(ready - launched),
            "cpu_ms": milliseconds(process_time_ns()),
            "threads": threads(),
        }
        for item in d.rows(block):
            audio = observe.samples(item, d.gamma.DEV)
            recording = measure(adapter, meter, audio)
            rows.append({k: item[k] for k in ("id", "team", "kind")} | recording)
        startup["threads_after"] = threads()
    finally:
        adapter.close()
    write_json(
        Path(os.environ[first.PREFIX + "RESULT"]),
        {
            "startup": startup,
            "rows": rows,
            "adapter_counts": adapter.counts,
            "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "process_cpu_ms": milliseconds(process_time_ns()),
            "warmup": silence["status"],
        },
    )
