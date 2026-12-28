from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter_ns

from inkling_duplex.speech import PhraseSynthesis

from .render import audio_hash, confirm, make_voice
from .study import DISRUPTION

RECOVERY = DISRUPTION["recovery"]


class Trial:
    def __init__(self, voice, expected, mode, prompt, delay, epoch=None):
        self.voice = voice
        self.expected = expected
        self.mode = mode
        self.prompt = prompt
        self.delay = delay
        self.epoch = epoch
        self.entered = Event()
        self.native = []
        self.times = {}
        self.cancel_calls = []
        self.stale = []
        self.returned = []
        self.delivered = []
        self.queued = 0
        self.before = self.after = None

    def monitor(self, name, run):
        def observe(*args, **kwargs):
            if "released" in self.times:
                return run(*args, **kwargs)
            entry = perf_counter_ns()
            if not self.entered.is_set():
                self.times["entry"] = entry
                self.entered.set()
            try:
                return run(*args, **kwargs)
            finally:
                self.native.append((name, entry, perf_counter_ns()))
        return observe

    def trigger(self):
        if not self.entered.wait(5):
            raise RuntimeError("No active inference")
        if self.epoch is not None:
            self.before = self.epoch(1)
        else:
            remaining = (self.times["entry"] + self.delay * 1_000_000 - perf_counter_ns()) / 1e9
            if remaining > 0:
                Event().wait(remaining)
        self.times["request"] = perf_counter_ns()

    def cancel(self):
        self.cancel_calls.append(perf_counter_ns())
        self.voice.cancel()
        self.times["cancelled"] = perf_counter_ns()
        if self.epoch is not None:
            self.after = self.epoch(0)

    def old(self, text):
        if text != self.prompt:
            self.queued += 1
        pcm = self.voice.synthesize(text)
        self.times.setdefault("released", perf_counter_ns())
        self.returned.append(len(pcm))
        return pcm

    def recover(self, text):
        self.times["next"] = perf_counter_ns()
        return self.voice.synthesize(text)

    def publish(self, text, pcm):
        self.times["published"] = perf_counter_ns()
        self.delivered.append((text, audio_hash(pcm)))

    def discard(self, text, pcm):
        self.stale.append(len(pcm))

    def replace(self, pool):
        def render(text):
            return self.old(text) if text == self.prompt else self.recover(text)

        def publish(text, pcm):
            if text == self.prompt:
                self.discard(text, pcm)
            else:
                self.publish(text, pcm)

        stream = PhraseSynthesis(pool, render, publish, lambda: True, self.cancel)
        stream.preview(self.prompt)
        running = stream.pending[1]
        self.trigger()
        stream.submit(RECOVERY)
        stream.finish()
        running.result()

    def run(self, pool):
        backend = self.voice.tts._load().sess
        sessions = {name: getattr(backend, name) for name in ("utterance", "vocoder")}
        original = {name: session.run for name, session in sessions.items()}
        for name, session in sessions.items():
            session.run = self.monitor(name, original[name])
        try:
            successor = PhraseSynthesis(pool, self.recover, self.publish, lambda: True, self.cancel)
            if self.mode == "direct_cancel":
                running = pool.submit(self.old, self.prompt)
                self.trigger()
                self.cancel()
                running.result()
                successor.submit(RECOVERY)
                successor.finish()
            elif self.mode == "invalidate_running_and_queued":
                current = Event()
                current.set()
                previous = PhraseSynthesis(pool, self.old, self.discard, current.is_set, self.cancel)
                if not previous.submit(self.prompt) or not previous.submit(RECOVERY):
                    raise RuntimeError("Queue setup failed")
                self.trigger()
                current.clear()
                self.cancel()
                successor.submit(RECOVERY)
                previous.finish()
                successor.finish()
            elif self.mode == "supersede_in_flight_preview":
                self.replace(pool)
            else:
                raise ValueError("Unexpected cancellation mode")
        finally:
            for name, session in sessions.items():
                session.run = original[name]
        return self.result()

    def result(self):
        times = self.times

        def since(key):
            return (times[key] - times["request"]) / 1e6 if key in times else None

        at = self.cancel_calls[0] if self.cancel_calls else None
        stage = next((name for name, begin, end in self.native if at is not None and begin <= at < end), None)
        return dict(
            mode=self.mode, delay_ms=self.delay, calls=len(self.cancel_calls), stage=stage,
            trigger_ms=(at - times["entry"]) / 1e6 if at is not None else None, cancel_ms=since("cancelled"),
            release_ms=since("released"), idle_ms=since("released" if self.mode == "direct_cancel" else "next"),
            recovered_ms=since("published"), stale_return_lengths=self.returned, stale_publication_lengths=self.stale,
            queued_stale_starts=self.queued, recovered=self.delivered == [(RECOVERY, self.expected)],
            group_epoch=[self.before, self.after] if self.epoch is not None else None,
        )


def run(work, build, job):
    voice = make_voice(work, build, job)
    expected = audio_hash(voice.synthesize(RECOVERY))
    confirm(voice, job["arm"])
    prompts = DISRUPTION["text_by_delay"]
    rows = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        if job["kind"] == "inflight":
            library = ctypes.CDLL(str(work / "build/synthesis.dylib"))
            epoch = library.SynthesisGroupEpoch
            epoch.argtypes = [ctypes.c_int]
            epoch.restype = ctypes.c_uint64
            rows.append(Trial(voice, expected, "direct_cancel", prompts[-1], None, epoch).run(pool))
        else:
            for mode in DISRUPTION["modes"]:
                for delay, prompt in zip(DISRUPTION["delays_ms"], prompts, strict=True):
                    rows.append(Trial(voice, expected, mode, prompt, delay).run(pool))
    return dict(arm=job["arm"], expected=expected, events=rows)
