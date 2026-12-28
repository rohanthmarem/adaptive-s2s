from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from queue import Empty
from threading import Event, Lock, get_native_id
from time import perf_counter_ns, process_time_ns

import numpy as np

from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.engine import synthesize_with_style
from inkling_duplex.handoff import FrameInbox, Publications
from inkling_duplex.live import Player
from inkling_duplex.speech import PhraseSynthesis
from scripts.synthesis_first_audio_v6.render import style_for, wave_hash

from .study import FIXTURES, ORDER

BLOCK = ORDER["block"]
PERIOD = 1_000_000_000 * BLOCK // ORDER["rate"]
ENERGY = BLOCK * 10 ** (ORDER["nonquiet_dbfs"] / 10)


def advance(due, actual):
    missed = max(0, (actual - due) // PERIOD)
    return due + (1 + missed) * PERIOD, missed


@dataclass
class Utterance:
    key: int
    text: str
    style: object
    thread: int = 0
    engine_start: int = 0
    engine_end: int = 0
    ready: int = 0
    samples: int = 0
    sent: int = 0


class Loop:
    def __init__(self, voice, pool):
        self.voice = voice
        self.pool = pool
        self.frames = FrameInbox()
        self.audio = Publications(self.frames)
        self.player = Player()
        self.output = Lock()
        self.timer = Event()
        self.receiving = Event()
        self.turn = None
        self.frame = np.zeros(512, np.float32)
        self.request = EndpointAudio.capture(self.frame, "Explain that.", ())

    def __enter__(self):
        self.replies = ThreadPoolExecutor(2, thread_name_prefix="inkling-reply")
        self.inbox = ThreadPoolExecutor(1, thread_name_prefix="v7-publication")
        self.listener = self.inbox.submit(self._consume)
        try:
            self.replies.submit(get_native_id).result(timeout=2)
            if not self.receiving.wait(2):
                raise TimeoutError("Publication loop unavailable")
        except BaseException:
            self._close()
            raise
        self.due = perf_counter_ns() + PERIOD
        return self

    def __exit__(self, kind, error, traceback):
        self._close()

    def _close(self):
        self.frames.put(None)
        self.replies.shutdown(wait=True, cancel_futures=True)
        self.inbox.shutdown(wait=True)
        self.listener.result()

    def _consume(self):
        self.receiving.set()
        while True:
            try:
                frame = self.frames.get(timeout=0.05)
            except Empty:
                frame = False
            if frame is None:
                return
            while not self.audio.empty():
                key, revision, samples, text = self.audio.get()
                if samples is None:
                    continue
                with self.output:
                    turn = self.turn
                    if turn is None or key != turn.key or revision or turn.text != text or turn.ready:
                        raise ValueError("Stale, duplicate or changed publication")
                    self.player.enqueue(samples, text)
                    turn.samples = len(samples)
                    turn.ready = perf_counter_ns()

    def _deliver(self, turn, entered, release, active):
        def respond(request, current):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Missing validated reply")
            return turn.text if current() else None

        def synthesize(text):
            turn.thread = get_native_id()
            turn.engine_start = perf_counter_ns()
            samples = synthesize_with_style(self.voice, text, turn.style)
            turn.engine_end = perf_counter_ns()
            return samples

        def publish(text, samples):
            self.audio.put((turn.key, 0, samples, text))

        speech = PhraseSynthesis(self.pool, synthesize, publish, active.is_set, self.voice.cancel)
        self.request.deliver(respond, active.is_set, lambda text, ready_s: speech.submit(text))
        speech.finish()
        self.audio.put((turn.key, 0, None, ""))
        return perf_counter_ns(), process_time_ns()

    def _wait(self, due):
        self.timer.wait(max(0.0, (due - perf_counter_ns()) / 1e9))

    def _tick(self):
        self._wait(self.due)
        self.frames.put(self.frame)
        with self.output:
            queued = self.player.active
            block = self.player.pull(BLOCK)
            now = perf_counter_ns()
            turn = self.turn
            n = min(BLOCK, turn.samples - turn.sent) if queued else 0
            turn.sent += n
        late = max(0, now - self.due)
        self.due, missed = advance(self.due, now)
        if self.listener.done():
            self.listener.result()
            raise RuntimeError("Publication receiver stopped")
        return now, block, n, late, missed

    def _collect(self, turn, task, started, cpu):
        first = audible = None
        late = missed = stalls = 0
        chunks = []
        while not task.done() or audible is None:
            if task.done():
                task.result()
                if audible is None and turn.ready and turn.sent == turn.samples:
                    raise ValueError("All queued samples were silent")
            if perf_counter_ns() - started > 6_000_000_000:
                raise TimeoutError("No timely nonquiet callback")
            at, block, n, offset, dropped = self._tick()
            missed += dropped
            late = max(late, offset)
            if not n:
                if first is not None and turn.sent < turn.samples:
                    stalls += 1
                continue
            if first is None:
                first = at
            if audible is None and float(np.dot(block, block)) >= ENERGY:
                audible = at
            chunks.append(block[:n])
        finish, finished_cpu = task.result()
        with self.output:
            if turn.sent < turn.samples:
                chunks.append(self.player.pull(turn.samples - turn.sent))
                turn.sent = turn.samples
            pcm = np.concatenate(chunks)
            if (not np.isfinite(pcm).all() or len(pcm) != turn.samples or self.player.active
                    or self.player.played[-1] != (turn.text, turn.samples, turn.samples)):
                raise ValueError("Incomplete speech handoff")
        return dict(
            thread=turn.thread, sha256=wave_hash(pcm), samples=turn.samples,
            first_ready_ms=(turn.ready - started) / 1e6, first_transfer_ms=(first - started) / 1e6,
            first_nonquiet_ms=(audible - started) / 1e6, render_ms=(finish - started) / 1e6,
            queue_ms=(turn.engine_start - started) / 1e6, synthesis_ms=(turn.engine_end - turn.engine_start) / 1e6,
            cpu_ms=(finished_cpu - cpu) / 1e6, max_late_ms=late / 1e6, missed_ticks=missed, stalls=stalls,
            start_ns=started, end_cpu_ns=finished_cpu,
        )

    def run(self, job):
        idle_start = perf_counter_ns()
        kind, name, speed, text = FIXTURES[job["case"]]
        self.voice.voice = name
        turn = Utterance(job["position"] + 1, text, style_for(speed))
        with self.output:
            self.turn = turn
            self.player.start_turn()
        active, entered, release = Event(), Event(), Event()
        active.set()
        task = self.replies.submit(self._deliver, turn, entered, release, active)
        try:
            if not entered.wait(2):
                raise TimeoutError("Reply executor unavailable")
            idle_missed = 0
            for _ in range(job["idle_ticks"] - 1):
                _, block, n, _, dropped = self._tick()
                idle_missed += dropped
                if n or block.any():
                    raise ValueError("Output preceded validated text")
            self._wait(self.due - job["phase_ms"] * 1_000_000)
            cpu = process_time_ns()
            started = perf_counter_ns()
            phase = (self.due - started) / 1e6
            release.set()
            row = self._collect(turn, task, started, cpu)
            return job | row | dict(
                idle_ms=(started - idle_start) / 1e6, idle_missed_ticks=idle_missed, actual_phase_ms=phase, kind=kind,
                voice=name, style_speed=speed, engine_speed=self.voice.tts.engine_speed(speed or 1.0, name),
            )
        except BaseException:
            active.clear()
            release.set()
            self.voice.cancel()
            raise
