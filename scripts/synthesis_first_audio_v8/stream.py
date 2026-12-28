from __future__ import annotations

from dataclasses import dataclass, field
from queue import Empty
from threading import Event, get_native_id
from time import perf_counter_ns, process_time_ns

import numpy as np

from inkling_duplex.engine import Settings, generate_reply, synthesize_with_style
from inkling_duplex.live import LiveComponents
from inkling_duplex.llm import Turn
from inkling_duplex.speech import PhraseSynthesis
from scripts.synthesis_first_audio_v6.render import style_for, wave_hash
from scripts.synthesis_first_audio_v7.loop import BLOCK, ENERGY, PERIOD, Loop

from .study import ORDER
from .traces import Trace, digest


class RecordedPieces:
    def __init__(self, case, wait):
        self.case = case
        self.wait = wait
        self.start = self.last = self.late = 0

    def _release(self, at):
        due = self.start + round(at * 1e9)
        self.wait(due)
        self.last = at
        self.late = max(self.late, perf_counter_ns() - due)

    def stream(self, prompt, stats):
        self.start = perf_counter_ns()
        for piece, at in zip(self.case["pieces"], self.case["token_times"], strict=True):
            self._release(at)
            yield piece
        self._release(self.case["total_s"])


@dataclass
class Reply:
    key: int
    trace: Trace
    style: object
    samples: int = 0
    sent: int = 0
    content_span: tuple[int, int] | None = None
    start: int = 0
    received: int = 0
    rendering: int = 0
    complete: bool = False
    entries: list = field(default_factory=list)

    def ms(self, now):
        return (now - self.start) / 1e6


def starvation(gaps, samples):
    actual = [missing for offset, missing in gaps if offset < samples]
    return dict(gap_ticks=len(actual), gap_samples=sum(actual))


class StreamingLoop(Loop):
    def __init__(self, speaker, pool, original):
        if (BLOCK != ORDER["block"] or PERIOD != 1_000_000_000 * BLOCK // ORDER["rate"]
                or ENERGY != BLOCK * 10 ** (ORDER["nonquiet_dbfs"] / 10)):
            raise ValueError("Changed callback parameters")
        super().__init__(speaker, pool)
        self.original = original
        self.settings = Settings()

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
                with self.output:
                    turn = self.turn
                    if turn is None or key != turn.key or revision or turn.complete:
                        raise ValueError("Stale or duplicate V8 publication")
                    i = turn.received
                    if samples is None:
                        if i != len(turn.trace.phrases) or text:
                            raise ValueError("Incomplete V8 delivery")
                        turn.complete = True
                        continue
                    if turn.trace.phrases[i] != text or samples.dtype != np.float32 or samples.ndim != 1:
                        raise ValueError("Unexpected V8 text or PCM")
                    if i == turn.trace.content:
                        turn.content_span = turn.samples, turn.samples + len(samples)
                    self.player.enqueue(samples, text)
                    turn.entries[i].update(ready_ms=turn.ms(perf_counter_ns()), samples=len(samples))
                    turn.received += 1
                    turn.samples += len(samples)

    def _deliver(self, turn, parts, entered, release, active):
        def synthesize(text):
            began = perf_counter_ns()
            i = turn.rendering
            if text != turn.trace.phrases[i]:
                raise ValueError("V8 out-of-order synthesis")
            samples = synthesize_with_style(parts.voice, text, turn.style)
            end = perf_counter_ns()
            if self.original.last_style is not turn.style:
                raise ValueError("Style directive lost on the render worker")
            turn.entries[i].update(
                start_ms=turn.ms(began), inner_ms=turn.ms(self.original.entered_ns), end_ms=turn.ms(end),
                scheduler=get_native_id(), worker=self.original.call_thread,
            )
            turn.rendering += 1
            return samples

        def publish(text, samples):
            self.audio.put((turn.key, 0, samples, text))

        speech = PhraseSynthesis(self.pool, synthesize, publish, active.is_set, parts.voice.cancel)

        def submit(text, ready_s):
            at = perf_counter_ns()
            i = len(turn.entries)
            if text != turn.trace.phrases[i] or parts.llm.last != turn.trace.confirmed[i]:
                raise ValueError("Replayed phrase identity or authorization changed")
            turn.entries.append(dict(confirm_ms=turn.ms(at), source_s=parts.llm.last))
            return speech.submit(text)

        entered.set()
        if not release.wait(5):
            raise TimeoutError("Replay start missing")
        try:
            generate_reply(parts.llm, self.settings, [Turn("user", "Explain that.")], submit)
        finally:
            speech.finish()
        self.audio.put((turn.key, 0, None, ""))
        return perf_counter_ns(), process_time_ns()

    def _collect(self, turn, task, replay, cpu):
        chunks, gaps = [], []
        first = audible = content = None
        late = missed = 0
        while not task.done() or not turn.complete or content is None:
            if task.done():
                task.result()
                if turn.complete and turn.sent == turn.samples and content is None:
                    raise ValueError("No nonquiet content")
            if perf_counter_ns() - turn.start > 8_000_000_000:
                raise TimeoutError("V8 turn did not finish")
            at, block, n, lag, skipped = self._tick()
            late = max(late, lag)
            missed += skipped
            if first is None and n:
                first = at
            if first is not None and n < BLOCK:
                gaps.append((turn.sent, BLOCK - n))
            if n:
                chunks.append(block[:n])
                if audible is None and float(np.dot(block, block)) >= ENERGY:
                    audible = at
                if content is None and turn.content_span is not None:
                    start, stop = turn.content_span
                    offset = turn.sent - n
                    part = block[max(0, start - offset):min(n, max(0, stop - offset))]
                    if part.size and float(np.dot(part, part)) >= ENERGY:
                        content = at

        finish, end_cpu = task.result()
        with self.output:
            if turn.sent < turn.samples:
                chunks.append(self.player.pull(turn.samples - turn.sent))
                turn.sent = turn.samples
            pcm = np.concatenate(chunks)
            history = self.player.played[-turn.received:]
            if (pcm.size != turn.samples or not np.isfinite(pcm).all() or self.player.active
                    or len(history) != len(turn.trace.phrases) or turn.rendering != turn.received):
                raise ValueError("Incomplete V8 speaker drain")
        cursor = 0
        for text, entry, played in zip(turn.trace.phrases, turn.entries, history, strict=True):
            length = entry["samples"]
            if length <= 0 or played != (text, length, length):
                raise ValueError("Invalid V8 playback history")
            entry.update(text_sha256=digest(text), sha256=wave_hash(pcm[cursor:cursor + length]))
            cursor += length
        first_entry = turn.entries[0]
        return dict(
            samples=turn.samples, sha256=wave_hash(pcm), phrases=turn.entries, content_index=turn.trace.content,
            first_ready_ms=first_entry["ready_ms"], first_transfer_ms=turn.ms(first),
            first_nonquiet_ms=turn.ms(audible), first_content_ms=turn.ms(content),
            confirm_ms=first_entry["confirm_ms"], queue_ms=first_entry["start_ms"] - first_entry["confirm_ms"],
            dispatch_ms=first_entry["inner_ms"] - first_entry["start_ms"],
            synthesis_ms=first_entry["end_ms"] - first_entry["start_ms"],
            active_ms=sum(p["end_ms"] - p["start_ms"] for p in turn.entries),
            render_ms=turn.ms(finish), cpu_ms=(end_cpu - cpu) / 1e6, full_handoff_ms=turn.entries[-1]["ready_ms"],
            stream_start_ms=turn.ms(replay.start), replay_late_ms=replay.late / 1e6, source_s=replay.last,
            max_late_ms=late / 1e6, missed_ticks=missed, start_ns=turn.start, end_cpu_ns=end_cpu,
            **starvation(gaps, turn.samples),
        )

    def run(self, job, trace):
        began = perf_counter_ns()
        turn = Reply(job["position"] + 1, trace, style_for(trace.case["speed"]))
        with self.output:
            self.turn = turn
            self.player.start_turn()
        replay = RecordedPieces(trace.case, self._wait)
        parts = LiveComponents(None, None, None, self.voice, replay)
        active, entered, release = Event(), Event(), Event()
        active.set()
        task = self.replies.submit(self._deliver, turn, parts, entered, release, active)
        try:
            if not entered.wait(2):
                raise TimeoutError("Reply executor unavailable")
            idle_missed = 0
            for _ in range(ORDER["idle_ticks"] - 1):
                _, block, n, _, skipped = self._tick()
                idle_missed += skipped
                if n or block.any():
                    raise ValueError("Samples leaked into V8 idle time")
            self._wait(self.due - job["phase_ms"] * 1_000_000)
            cpu = process_time_ns()
            turn.start = perf_counter_ns()
            phase = (self.due - turn.start) / 1e6
            release.set()
            data = self._collect(turn, task, replay, cpu)
            return job | data | dict(
                group=digest(trace.case["group"]), source=digest(trace.case["id"]),
                idle_ms=(turn.start - began) / 1e6, actual_phase_ms=phase, idle_missed_ticks=idle_missed,
                voice=self.original.voice, rate=ORDER["rate"], style_speed=turn.style.speed,
                engine_speed=self.original.tts.engine_speed(turn.style.speed, self.original.voice),
            )
        except BaseException:
            active.clear()
            release.set()
            self.voice.cancel()
            raise
