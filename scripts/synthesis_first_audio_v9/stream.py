from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter_ns

from inkling_duplex.handoff import MIN_SAMPLES
from inkling_duplex.live import MicSource, wake_on_audio
from inkling_duplex.synthesis_continuation import wake_continuations
from scripts.synthesis_first_audio_v7.loop import BLOCK, advance
from scripts.synthesis_first_audio_v8.stream import StreamingLoop


@dataclass(frozen=True, slots=True)
class Tick:
    due_ms: float
    cut_ms: float
    done_ms: float
    sent: int
    buffered: int
    taken: int
    input_waiting: int
    publications: int
    mic_ms: float | None = None


def stage(packet, tick):
    for name, key in (
        ("authorization", "confirm_ms"), ("scheduler", "start_ms"), ("synthesis", "end_ms"),
        ("post_render", "put_start_ms"), ("publication", "put_ms"),
    ):
        if packet[key] > tick.cut_ms:
            return name
    if packet["claim_ms"] > tick.cut_ms:
        if tick.input_waiting and (tick.input_waiting > 1 or tick.mic_ms is None or packet["put_ms"] >= tick.mic_ms):
            return "input_backlog"
        return "consumer_wait"
    return "player_enqueue" if packet["ready_ms"] > tick.cut_ms else "available"


def inventory(packets, tick):
    def buffer(key):
        return sum(p["samples"] for p in packets if p[key] <= tick.cut_ms) - tick.sent

    rendered, published = buffer("end_ms"), buffer("put_ms")
    if not (rendered >= published >= tick.buffered == buffer("ready_ms") >= 0
            and tick.taken == min(BLOCK, tick.buffered)):
        raise ValueError("Inconsistent sample inventory at playback")
    final_rendered = packets[-1]["end_ms"] <= tick.cut_ms
    return dict(rendered_buffer=rendered, published_buffer=published,
                producer_shortfall=0 if final_rendered else max(0, BLOCK - rendered))


def boundaries(packets, ticks):
    result = []
    offset = 0
    for i, packet in enumerate(packets[1:], 1):
        offset += packets[i - 1]["samples"]
        due = next((t for t in ticks if t.sent <= offset <= t.sent + t.taken and offset < t.sent + BLOCK), None)
        misses = [
            dict(stage=stage(packet, t), demand=asdict(t), missing=BLOCK - t.taken, **inventory(packets, t))
            for t in ticks if t.sent + t.taken == offset and t.taken < BLOCK
        ]
        edge = dict(index=i, offset=offset, misses=misses, gap_samples=sum(m["missing"] for m in misses),
                    stage="offline_drain", demand=None)
        if due is not None:
            edge.update(
                stage=stage(packet, due), demand=asdict(due), prefix_remaining=offset - due.sent,
                scheduled_render_slack_ms=due.due_ms - packet["end_ms"],
                render_slack_ms=due.cut_ms - packet["end_ms"], enqueue_slack_ms=due.cut_ms - packet["ready_ms"],
                publication_slack_ms=due.cut_ms - packet["put_ms"], **inventory(packets, due),
            )
        result.append(edge)
    return result


class ObservedQueue:
    def __init__(self, arm):
        self.continuations = arm == "W"
        self.port = (wake_continuations if self.continuations else wake_on_audio)(MicSource())
        self.frames = self.port.frames

    def reset(self):
        with self.frames.changed:
            if self.port.pending or self.frames.signaled:
                raise ValueError("Undrained publication from previous turn")
            self.events = []
            self.claimed = self.failures = 0
            self.finished = False

    def put(self, item):
        begin = perf_counter_ns()
        samples = item[2]
        with self.frames.changed:
            before = self.frames.signaled
            queued = len(self.port.pending)
            inputs = len(self.frames.pending)
            self.port.put(item)
            published = perf_counter_ns()
            notified = self.frames.signaled and not before
            if samples is None:
                self.failures += int(notified)
                return
            if not self.events:
                self.short = len(samples) < MIN_SAMPLES
            expected = not self.short or (self.continuations and self.claimed > 0)
            self.failures += int(notified != (expected and not before))
            self.events.append(dict(
                put_start=begin, put=published, prior_claims=self.claimed, notified=notified, signaled_before=before,
                input_at_put=inputs, queued_at_put=queued,
                opportunity=self.short and self.claimed > 0 and not (before or inputs or queued),
            ))

    def empty(self):
        return self.port.empty()

    def get(self):
        with self.frames.changed:
            item = self.port.get()
            at = perf_counter_ns()
            if item[2] is None:
                self.finished = True
            else:
                self.events[self.claimed].update(claim=at, input_at_claim=len(self.frames.pending))
                self.claimed += 1
            return item

    def annotate(self, turn):
        if not self.finished or self.claimed != len(turn.entries):
            raise ValueError("Missing phrase or end marker")
        for entry, event in zip(turn.entries, self.events, strict=True):
            for key in ("put_start", "put", "claim"):
                entry[key + "_ms"] = turn.ms(event.pop(key))
            entry.update(event, wait_ms=entry["claim_ms"] - entry["put_ms"],
                         enqueue_ms=entry["ready_ms"] - entry["claim_ms"])


class ObservedLoop(StreamingLoop):
    def __init__(self, voice, pool, original, arm):
        super().__init__(voice, pool, original)
        self.audio = ObservedQueue(arm)
        self.frames = self.audio.frames

    def _tick(self):
        due = self.due
        self._wait(due - self.mic_lead)
        mic = perf_counter_ns()
        self.frames.put(self.frame)
        if self.mic_lead:
            self._wait(due)
        with self.output:
            turn = self.turn
            sent = turn.sent
            buffered = turn.samples - sent
            queued = self.player.active
            inputs = len(self.frames.pending)
            pending = len(self.audio.port.pending)
            cut = perf_counter_ns()
            block = self.player.pull(BLOCK)
            now = perf_counter_ns()
            n = min(BLOCK, buffered) if queued else 0
            turn.sent += n
        if turn.start:
            self.ticks.append(Tick(turn.ms(due), turn.ms(cut), turn.ms(now), sent, buffered, n,
                                   inputs, pending, turn.ms(mic)))
        self.due, missed = advance(due, now)
        if self.listener.done():
            self.listener.result()
            raise RuntimeError("Publication receiver stopped")
        return now, block, n, max(0, now - due), missed

    def run(self, job, trace):
        self.ticks = []
        self.mic_lead = job["mic_lead_ms"] * 1_000_000
        self.audio.reset()
        row = super().run(job, trace)
        self.audio.annotate(self.turn)
        edges = boundaries(row["phrases"], self.ticks)
        first = row["phrases"][0]
        return row | dict(
            first_handoff_ms=first["ready_ms"] - first["end_ms"], boundaries=edges,
            notifications_failed=self.audio.failures, timed_callbacks=len(self.ticks),
        )
