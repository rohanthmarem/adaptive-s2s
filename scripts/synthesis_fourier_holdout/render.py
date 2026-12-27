from __future__ import annotations

import os
import resource
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter_ns
from types import SimpleNamespace

from scripts.synthesis_fourier.bundle import LIBRARY, Counters, clock, elapsed, threads
from scripts.synthesis_fourier.render import location, pack_stats, validate_pack
from scripts.synthesis_margin import render
from scripts.synthesis_margin.cases import DELAYS_MS, INTERRUPT

from .study import HELD, RECOVERY, RULES


def block(work, output, job):
    launch = int(os.environ["SYNTHESIS_FAST_START_NS"])
    directory, mode = location(work, job["arm"])
    initial = threads()
    begin = clock()
    voice = render.initialize(directory, mode)
    setup = elapsed(begin)
    loaded = threads()
    cases = HELD[job["group"]]
    with ThreadPoolExecutor(max_workers=1) as pool:
        cold = render.measure(voice, pool, cases[job["cold"]], launch=launch)
        warm = {}
        for index in job["positions"]:
            path = output / f"turn{index}.npz" if job["repeat"] == 0 else None
            warm[str(index)] = render.measure(voice, pool, cases[index], path)
        active = threads()
        pack = []
        if job["arm"] == "candidate":
            pack = Counters(directory / "bundles/margin" / LIBRARY).snapshot()
            validate_pack(pack, job["identity"]["thresholds"])
            if any(row["calls"] for row in pack):
                raise ValueError("Profiling contaminated a timed block")
    return dict(
        cold=cold, warm=warm, setup=setup, preparation=pack_stats(pack),
        threads=dict(before=initial, after_setup=loaded, with_pool=active),
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )


class Interruption:
    def __init__(self, voice, expected, mode, delay):
        self.voice = voice
        self.expected = expected
        self.mode = mode
        self.delay = delay
        self.backend = voice.tts._load().sess
        self.original = self.backend.run
        self.entered = Event()
        self.pending = Event()
        self.cancel_calls = []
        self.stale_returns = []
        self.stale_publications = []
        self.fresh_publications = []
        self.native = []
        self.queued_starts = 0
        self.times = {}

    def observe_native(self, name, original):
        def measured(*args, **kwargs):
            if "exit" in self.times:
                return original(*args, **kwargs)
            begin = perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                self.native.append((name, begin, perf_counter_ns()))
        return measured

    def observe(self, *args, **kwargs):
        if self.entered.is_set():
            return self.original(*args, **kwargs)
        self.times["entry"] = perf_counter_ns()
        self.entered.set()
        try:
            return self.original(*args, **kwargs)
        finally:
            self.times["exit"] = perf_counter_ns()

    def cancel(self):
        started = perf_counter_ns()
        self.times.setdefault("request", started)
        self.cancel_calls.append(started)
        self.voice.cancel()
        self.times["cancel_end"] = perf_counter_ns()

    def interrupted(self, text):
        if text != INTERRUPT:
            self.queued_starts += 1
        pcm = self.voice.synthesize(text)
        self.stale_returns.append(len(pcm))
        self.times["released"] = perf_counter_ns()
        return pcm

    def replacement(self, text):
        self.times["next"] = perf_counter_ns()
        return self.voice.synthesize(text)

    def publish(self, text, pcm):
        self.times["published"] = perf_counter_ns()
        self.fresh_publications.append((text, render.audio_hash(pcm)))

    def stale(self, text, pcm):
        self.stale_publications.append(len(pcm))

    def wait_for_inference(self):
        if not self.entered.wait(5):
            raise RuntimeError("The interrupted phrase did not enter inference")
        remaining = (self.times["entry"] + self.delay * 1_000_000 - perf_counter_ns()) / 1e9
        if remaining > 0:
            self.pending.wait(remaining)
        self.times["request"] = perf_counter_ns()

    def invalidate(self, pool):
        from inkling_duplex.speech import PhraseSynthesis

        current = Event()
        current.set()
        old = PhraseSynthesis(pool, self.interrupted, self.stale, current.is_set, self.cancel)
        successor = PhraseSynthesis(pool, self.replacement, self.publish, lambda: True, self.cancel)
        if not old.submit(INTERRUPT) or not old.submit(RECOVERY):
            raise RuntimeError("The controller rejected current work")
        self.wait_for_inference()
        current.clear()
        self.cancel()
        successor.submit(RECOVERY)
        old.finish()
        successor.finish()

    def supersede(self, pool):
        from inkling_duplex.speech import PhraseSynthesis

        def synthesize(phrase):
            return self.interrupted(phrase) if phrase == INTERRUPT else self.replacement(phrase)

        def deliver(phrase, pcm):
            if phrase == INTERRUPT:
                self.stale(phrase, pcm)
            else:
                self.publish(phrase, pcm)

        stream = PhraseSynthesis(pool, synthesize, deliver, lambda: True, self.cancel)
        stream.preview(INTERRUPT)
        preview = stream.pending[1]
        self.wait_for_inference()
        stream.submit(RECOVERY)
        stream.finish()
        preview.result()

    def run(self, pool):
        direct = None
        native = []
        if isinstance(self.backend, render.ContextSession):
            for name in ("utterance", "vocoder"):
                session = getattr(self.backend, name)
                native.append((session, session.run))
                session.run = self.observe_native(name, session.run)
        self.backend.run = self.observe
        try:
            if self.mode == "direct_cancel":
                monitored = SimpleNamespace(tts=self.voice.tts, synthesize=self.interrupted, cancel=self.cancel)
                try:
                    direct = render.interrupt(monitored, self.delay)
                except RuntimeError as exc:
                    if str(exc) != "Cancellation did not reach the measured inference":
                        raise
                self.publish(RECOVERY, self.replacement(RECOVERY))
            elif self.mode == "invalidate_running_and_queued":
                self.invalidate(pool)
            elif self.mode == "supersede_in_flight_preview":
                self.supersede(pool)
            else:
                raise ValueError("Unexpected interruption condition")
        finally:
            self.backend.run = self.original
            for session, original in native:
                session.run = original
        return self.result(direct)

    def result(self, direct):
        times = self.times
        start = times.get("request")

        def relative(key):
            return (times[key] - start) / 1e6 if key in times and start is not None else None

        active = len(self.cancel_calls) == 1 and times["entry"] <= self.cancel_calls[0] < times["exit"]
        phases = self.native or [("graph", times["entry"], times["exit"])]
        stage = next((name for name, begin, end in phases if active and begin <= self.cancel_calls[0] < end), None)
        idle = direct["idle_ms"] if direct else relative("next")
        return dict(
            mode=self.mode, delay_ms=self.delay, active=active, cancel_calls=len(self.cancel_calls), active_stage=stage,
            trigger_ms=(self.cancel_calls[0] - times["entry"]) / 1e6 if self.cancel_calls else None,
            call_ms=direct["call_ms"] if direct else relative("cancel_end"),
            render_release_ms=relative("released"), idle_ms=idle, replacement_ms=relative("published"),
            raw_stale_samples=sum(self.stale_returns), stale_publications=len(self.stale_publications),
            stale_samples=sum(self.stale_publications), queued_stale_starts=self.queued_starts,
            stale_returns=len(self.stale_returns), fresh_publications=len(self.fresh_publications),
            recovered=self.fresh_publications == [(RECOVERY, self.expected)],
        )


def interruptions(work, arm):
    directory, mode = location(work, arm)
    voice = render.initialize(directory, mode)
    baseline = voice.synthesize(RECOVERY)
    if not len(baseline):
        raise ValueError("Cannot compare recovery to silence")
    expected = render.audio_hash(baseline)
    with ThreadPoolExecutor(max_workers=1) as pool:
        rows = [Interruption(voice, expected, kind, delay).run(pool)
                for kind in RULES["cancellation"]["modes"] for delay in DELAYS_MS]
    return dict(expected_sha256=expected, events=rows)
