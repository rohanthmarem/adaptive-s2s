from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_native_id
from time import perf_counter_ns, process_time_ns

import numpy as np

from inkling_duplex.engine import synthesize_with_style
from inkling_duplex.live import Player
from inkling_duplex.speech import PhraseSynthesis
from scripts.synthesis_first_audio_v6.render import RunTrace, style_for, wave_hash
from scripts.synthesis_first_audio_v7.study import FIXTURES

from .study import ORDER, PLAN

CANCEL = PLAN["probes"]["cancellation"]
PROFILE = PLAN["probes"]["attribution"]


def interrupt(original, speaker, scheduler, renderer, mode, trace, reference):
    player = Player()
    player.start_turn()
    live = Event()
    live.set()
    delivered = []
    prefix = np.empty(0, dtype=np.float32)
    style = style_for(trace.case["speed"])
    expected = trace.phrases[0]

    def synthesis(text):
        return synthesize_with_style(speaker, text, style)

    def publish(text, samples):
        delivered.append((text, len(samples), wave_hash(samples)))
        player.enqueue(samples, text)

    def speech(current):
        return PhraseSynthesis(scheduler, synthesis, publish, current, speaker.cancel)

    def expected_delivery():
        return delivered == [(expected, reference["samples"], reference["sha256"])]

    if mode == "after_transfer":
        head = speech(live.is_set)
        head.submit(expected)
        head.finish()
        if not expected_delivery() or reference["samples"] <= ORDER["block"]:
            raise ValueError("V8 cancellation requires a transferred prefix and a queued tail")
        prefix = player.pull(ORDER["block"])
        if not player.active:
            raise ValueError("No pending prefix to remove on interruption")
        delivered.clear()

    pending = speech(live.is_set)
    long_text = FIXTURES[CANCEL["text_case_v6"]][-1]
    watch = RunTrace(original, 1)
    renderer.submit(sys.setprofile, watch.observe).result(timeout=3)
    try:
        if mode == "preview":
            pending.preview(long_text)
        else:
            pending.submit(long_text)
            if mode == "queued":
                pending.submit("This continuation was superseded.")
        if not watch.began.wait(3):
            raise TimeoutError("V8 cancellation did not reach native inference")
        due = watch.calls[0][0] + CANCEL["ms_into_ort"] * 1_000_000
        Event().wait(max(0.0, (due - perf_counter_ns()) / 1e9))
        at = perf_counter_ns()
        if mode == "preview":
            pending.preview(None)
        else:
            live.clear()
            speaker.cancel()
        returned = perf_counter_ns()
        player.cut()
        pending.finish()
        released = scheduler.submit(perf_counter_ns).result(timeout=3)
    finally:
        renderer.submit(sys.setprofile, None).result(timeout=3)
    native = any(begin <= at < end for begin, end in watch.native if end is not None)
    leaked = sum(count for _, count, _ in delivered)
    muted = not player.active and not player.pull(ORDER["block"]).any()
    delivered.clear()
    player.start_turn()
    recovery = speech(lambda: True)
    recovery.submit(expected)
    recovery.finish()
    samples = player.pull(reference["samples"])
    exact = (expected_delivery() and not player.active and wave_hash(samples) == reference["sha256"]
             and wave_hash(prefix) == wave_hash(samples[:len(prefix)]))
    return dict(
        mode=mode, in_c_run=native, native_runs=len(watch.native), muted=bool(muted), stale=leaked,
        call_ms=(returned - at) / 1e6, released_ms=(released - at) / 1e6, recovered=exact,
        handed=len(prefix),
    )


def profile(codes, action):
    durations = {name: [] for name in codes.values()}
    starts = {}

    def observe(frame, event, arg):
        key = codes.get(frame.f_code)
        if key is None:
            return
        if event == "call":
            starts[id(frame)] = perf_counter_ns()
        elif event == "return":
            durations[key].append((perf_counter_ns() - starts.pop(id(frame))) / 1e6)

    sys.setprofile(observe)
    try:
        cpu = process_time_ns()
        start = perf_counter_ns()
        value = action()
        end = perf_counter_ns()
        finish = process_time_ns()
    finally:
        sys.setprofile(None)
    return value, dict(
        ms=(end - start) / 1e6, cpu_ms=(finish - cpu) / 1e6,
        calls={key: len(t) for key, t in durations.items()}, inclusive_ms={key: sum(t) for key, t in durations.items()},
    )


def attribute(original, mode):
    import onnxruntime as ort
    from phonemizer.backend import EspeakBackend
    from phonemizer.backend.espeak.api import EspeakAPI

    tokenizer = original.tts._load().tokenizer
    codes = {
        tokenizer.phonemize.__code__: "tokenizer",
        EspeakBackend.__init__.__code__: "espeak_backend",
        EspeakAPI.__init__.__code__: "espeak_api",
        ort.InferenceSession.run.__code__: "onnxruntime",
    }

    def probe():
        prime = None
        if mode == "tokenizer_only":
            _, prime = profile(codes, lambda: tokenizer.phonemize(PROFILE["prime"], lang="en-us"))
        samples, measured = profile(
            codes, lambda: synthesize_with_style(original, PROFILE["text"], style_for(PROFILE["style"])),
        )
        return dict(
            mode=mode, thread=get_native_id(), prime=prime, render=measured, samples=len(samples),
            sha256=wave_hash(samples), combined_ms=measured["ms"] + (prime["ms"] if prime else 0),
        )

    with ThreadPoolExecutor(1, thread_name_prefix="v8-attribution") as isolated:
        return isolated.submit(probe).result(timeout=6)
