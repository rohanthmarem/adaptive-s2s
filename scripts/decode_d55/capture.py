from __future__ import annotations

from contextlib import contextmanager
from threading import Lock
from time import perf_counter_ns as now, process_time_ns as cpu, sleep

from . import NS, PERIOD, RATE, TICK, pin, require, sha
from .shadow import ELIGIBLE, STOPS, Frozen, Shadow, empty


def partial_text(result):
    return " ".join(word for line in result.lines for word in line.text.split())


class Mailbox:
    def __init__(self, clock=now):
        self.clock = clock
        self.lock = Lock()
        self._events = []
        self._text = {}
        self._scores = {}

    def post(self, seq, samples, text, start, end):
        with self.lock:
            at = self.clock()
            require(0 <= start <= end <= at and all(r["sequence"] != seq for r in self._events),
                    "callback order")
            self._events.append(dict(sequence=seq, samples=samples, start=start, end=end,
                                     published=at, blank=not text, drained=None))
            if seq in ELIGIBLE:
                self._text[seq] = text

    def score(self, samples, scores, ready_ns):
        with self.lock:
            require(samples not in self._scores and ready_ns <= self.clock(), "listener clock")
            self._scores[samples] = (scores, ready_ns)

    def _paired(self):
        for event in self._events:
            seq, count = event["sequence"], event["samples"]
            if seq in ELIGIBLE and count in self._scores:
                scores, at = self._scores[count]
                yield event, scores, max(at, event["published"])

    def latest(self, cut):
        with self.lock:
            return max(((e["samples"], e["sequence"]) for e, _, at in self._paired() if at <= cut),
                       default=None)

    def drain(self):
        with self.lock:
            batch = []
            for e, scores, at in self._paired():
                seq = e["sequence"]
                if seq in self._text:
                    e["drained"] = self.clock()
                    batch.append((seq, e["samples"], self._text.pop(seq), scores, at))
            return batch

    def report(self):
        with self.lock:
            return [e | {"score": self._scores.get(e["samples"], (None, None))[1]} for e in self._events]


class Declined(Exception):
    pass


def observed_lane(owner, box):
    class Observed(owner):
        def _begin(self):
            super()._begin()
            stream = self._turn.decoder._stream
            require(stream._update_interval == 1.0 and "update_transcription" not in vars(stream),
                    "native callback")
            self._tap, self._native = stream, stream.update_transcription
            self._updates = []
            self._serial = self._samples = 0
            stream.update_transcription = self._observe

        def _observe(self, flags=0):
            start = now()
            result = self._native(flags)
            self._serial += 1
            self._updates.append((self._serial, partial_text(result), start, now()))
            return result

        def _deliver(self, index, block, record):
            super()._deliver(index, block, record)
            if len(record) == 4:
                self._samples += len(block)
                for seq, text, start, end in self._updates:
                    box.post(seq, self._samples, text, start, end)
                self._updates.clear()

        def _detach(self):
            if getattr(self, "_tap", None) is not None:
                del self._tap.update_transcription
                self._tap = self._native = None

        def _finish(self):
            self._detach()
            final = super()._finish()
            if final.status != "ok":
                require(final.status in {"empty", "over_window", "no_ticks", "unsupported", "no_path", "invalid"}
                        and not final.speech.words, "unknown alignment result")
                raise Declined(final)
            return final

        def _release(self):
            self._detach()
            super()._release()

    return Observed


def render(agent, text):
    return agent.render(system_prompt=agent.system, history=[], user_text=text.strip(), num_audio_tokens=0)


def code_for(scores):
    from inkling_duplex.tone_router import route_tone
    from scripts.v6_attention_reply import hard_cue

    require(scores.shape == (1, 8), "listener scores")
    return hard_cue("audio", int(route_tone(scores).codes[0]))


def draft_for(agent, sync, turn):
    from inkling_duplex.sentence_preview import CAP, _event
    from inkling_duplex.tone_reply import _MARKERS

    @contextmanager
    def stream(prompt, code):
        with agent.generator.stream(prompt, code, STOPS, CAP) as events:
            yield (_event(event, i) for i, event in enumerate(events))

    return Shadow(turn, lambda text: render(agent, text), code_for, stream, sync,
                  special=agent.special, invalid=_MARKERS)


def listen(agent, lane, payload, row, box, sync):
    import numpy as np

    clock = agent.source.attach(lane)
    shadow = draft_for(agent, sync, row["slot"]) if row["arm"] == "shadow" else None
    n = row["samples"]
    completed = False
    try:
        item = clock.begin()
        blocks = []
        origin = row["origin"] = now()
        end = origin + n * NS // RATE

        def ended():
            return now() >= end

        for offset in range(0, n, TICK):
            stop = min(offset + TICK, n)
            due = origin + stop * NS // RATE
            while (left := due - now()) > 0:
                sleep(left / NS)
            start = now()
            if stop == n:
                latest = box.latest(end)
                sealed = shadow.seal(end, latest=latest) if shadow else Frozen((), empty())
                sync()
                row["sealed"] = now()
            block = np.frombuffer(payload[4 * offset:4 * stop], dtype="<f4")
            item.push(block)
            listened = now()
            if stop < n:
                scores = item.stream._last.copy()
                box.score(stop, scores, now())
                for seq, samples, text, cue, at in box.drain():
                    if shadow and not ended():
                        shadow.observe(row["slot"], samples, text, cue, at, sequence=seq,
                                       next_tick_ns=due + PERIOD)
                if shadow and not ended():
                    shadow.advance(now(), due + PERIOD, ended=ended)
            blocks.append((start, listened, now()))
        row["finish_begin"] = now()
        try:
            final = item.finish()
        except Declined as failure:
            final, = failure.args
            item.stream.cancel()
        row["recognized"] = now()
        text, words = final.speech.text, final.speech.words
        row.update(alignment=final.status, word_count=len(words))
        identity = row["identity"]
        identity.update(final_asr=sha(text.encode()), aligned_words=pin(words), listener_scores=None, hard_code=None)
        if final.status == "ok":
            source = agent.source
            with source._lock:
                entry, source._latest = source._latest, None
                require(source._reader is clock and source._active is None and entry is not None
                        and entry[0].hex() == identity["input"] and entry[1] == text and entry[2] is item.stream
                        and item.size == n and len(item.tail) == n % TICK, "listener handoff")
            scores = item.stream.finish(item.tail)
            identity.update(listener_scores=sha(np.ascontiguousarray(scores, dtype="<f4")),
                            hard_code=code_for(scores))
        row["cue_ready"] = now()
        completed = True
    finally:
        try:
            if shadow and not completed:
                shadow.cancel()
        finally:
            clock.close()
    row["closed"] = now()
    row["updates"] = box.report()
    return transcript_record(row, blocks, lane.log, text, sealed)


def transcript_record(row, blocks, log, text, sealed):
    require(log["completed"] == len(blocks) and log["joined"] and log["released"] and log["separate_thread"]
            and log["pcm_sha256"] == row["identity"]["input"] and 1 <= log["peak_reserved"] <= 4,
            "capture integrity")
    if row["alignment"] == "ok":
        require("failure" not in log and log["words_sha256"] == row["identity"]["aligned_words"], "alignment")
    else:
        require(log["failure"] == "Declined", "unexpected worker stop")
    row["packets"] = [
        [front, posted, begin, end, listen, done]
        for (front, listen, done), (posted, begin, end, thread) in zip(blocks, log["calls"], strict=True)
    ]
    row["asr"] = {key: log[key] for key in ("peak_reserved", "drain_begin_ns", "drained_ns", "stages")}
    row["asr"]["thread_cpu"] = sum(x[3] for x in log["calls"]) + sum(x[2] for x in log["stages"].values())
    return text, sealed


def capture(agent, streams, payload, row, sync):
    from decode_live_asr_gamma.pipeline import StreamingASR
    from scripts.decode_d47 import checkpoint
    from scripts.decode_d51.observe import owner

    box = Mailbox()
    worker = observed_lane(owner(row["samples"]), box)
    log = {}
    start = now()
    lane = worker("worker", lambda: StreamingASR.load(**streams), row["identity"]["input"], log)
    try:
        row["asr_setup"] = now() - start
        checkpoint(row["memory"], "asr_loaded")
        sync()
        before = cpu()
        result = listen(agent, lane, payload, row, box, sync)
        row["capture_cpu"] = cpu() - before
    finally:
        lane.close()
    require(agent.source._reader is None and agent.source._active is None and agent.source._latest is None,
            "retained handoff")
    checkpoint(row["memory"], "asr_closed")
    return result
