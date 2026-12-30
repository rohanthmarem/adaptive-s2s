from __future__ import annotations

import hashlib
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, field
from numbers import Integral
from threading import Event, Lock
from time import perf_counter_ns, process_time_ns, thread_time_ns

import numpy as np

from adaptive_s2s.config import DEFAULT_POLICY
from adaptive_s2s.tts import SAMPLE_RATE, KokoroTTS
from adaptive_s2s.types import VoiceControls

from .first_sentence import CAP, FirstSentence, _head, native_sentences
from .tone_reply import ToneReplies


STOPS = (248046, 248044)
MODES = ("whole", "split", "preview")
GAP = round(SAMPLE_RATE * DEFAULT_POLICY.base_pause_ms / 1000)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _ids(values):
    return _sha(np.asarray(values, dtype="<i8").tobytes())


def _pcm(values):
    return _sha(values.astype("<f4", copy=False).tobytes())


def _check(samples):
    if (
        not isinstance(samples, np.ndarray)
        or np.ma.isMaskedArray(samples)
        or samples.ndim != 1
        or samples.dtype != np.float32
        or not samples.size
        or not np.isfinite(samples).all()
        or np.max(np.abs(samples)) < 1e-5
    ):
        raise ValueError("Expected finite, non-silent native mono float32 PCM")


@dataclass
class _Call:
    sentence: str
    start: int
    end: int = 0
    samples: np.ndarray | None = None


class _Trace:
    def __init__(self, model, calls):
        self.model = model
        self.calls = calls

    def create(self, sentence, *, voice, speed, lang):
        if (voice, speed, lang) != ("af_heart", 1.0, "en-us"):
            raise ValueError("Unexpected voice settings")
        call = _Call(sentence, perf_counter_ns())
        self.calls.append(call)
        try:
            samples, rate = self.model.create(sentence, voice=voice, speed=speed, lang=lang)
            call.samples = np.asarray(samples, np.float32).reshape(-1)
            return samples, rate
        finally:
            call.end = perf_counter_ns()


class OnsetKokoro(KokoroTTS):
    _calls = None

    def _load(self):
        model = super()._load()
        return model if self._calls is None else _Trace(model, self._calls)

    def render(self, work):
        self._calls = work.calls
        cpu = thread_time_ns()
        work.start = perf_counter_ns()
        try:
            samples, rate = self.synthesize(
                work.text, VoiceControls(), is_current=lambda: not work.aborted.is_set()
            )
            if rate != SAMPLE_RATE:
                raise ValueError("Kokoro changed its sample rate")
            work.samples = samples
        finally:
            work.end = perf_counter_ns()
            work.cpu = thread_time_ns() - cpu
            self._calls = None


@dataclass
class _Work:
    text: str
    preview: bool
    issued: int = field(default_factory=perf_counter_ns)
    calls: list[_Call] = field(default_factory=list)
    aborted: Event = field(default_factory=Event)
    start: int = 0
    end: int = 0
    cpu: int = 0
    samples: np.ndarray | None = None
    released: int | None = None
    discard: int | None = None


class Revocation:
    def __init__(self):
        self._lock = Lock()
        self._live = True
        self._used = False
        self._pending = None

    def _claim(self):
        with self._lock:
            if self._used:
                raise ValueError("Use a fresh revocation for each turn")
            self._used = True

    def _current(self):
        with self._lock:
            return self._live

    def _launch(self, pool, voice, work):
        with self._lock:
            if not self._live:
                return False
            if self._pending is not None:
                raise RuntimeError("Only one synthesis may be in flight")
            self._pending = work, pool.submit(voice.render, work), voice
            return True

    def _abort(self):
        if self._pending is not None:
            work, future, voice = self._pending
            if not work.aborted.is_set():
                work.discard = perf_counter_ns()
                work.aborted.set()
                if not future.cancel() and future.running():
                    voice.cancel()

    def _discard(self):
        with self._lock:
            self._abort()

    def cancel(self):
        with self._lock:
            self._live = False
            self._abort()

    def _drain(self):
        with self._lock:
            pending = self._pending
        if pending is None:
            return None
        work, future, _ = pending
        try:
            future.result()
        except CancelledError:
            if not future.cancelled() or not work.aborted.is_set():
                raise
        finally:
            with self._lock:
                self._pending = None
        return work

    def _release(self, work, chunk, queue):
        with self._lock:
            if self._live and not work.aborted.is_set():
                queue.append(chunk)
                work.released = perf_counter_ns()
                return True
            return False


def _event(event, index):
    token = event.token_id
    if (
        not isinstance(token, Integral) or isinstance(token, bool) or not 0 <= token < 248320
        or type(event.index) is not int or event.index != index or index >= CAP
        or event.is_stop is not (token in STOPS)
        or event.finish_reason != ("stop" if token in STOPS else "length" if index == CAP - 1 else None)
    ):
        raise ValueError("Malformed native generation event")
    return int(token)


def _assemble(chunks):
    if len(chunks) == 1:
        return chunks[0]
    return np.concatenate(chunks)


def _audio(queue, works, sentences, start):
    if not queue:
        return None
    calls = [call for w in works if w.released is not None for call in w.calls]
    if tuple(c.sentence for c in calls) != sentences[:len(calls)]:
        raise ValueError("Changed native sentence sequence")
    audio = _assemble(queue)
    segments = []
    cursor = 0
    for i, call in enumerate(calls):
        raw = call.samples
        _check(raw)
        stop = cursor + len(raw)
        if raw.tobytes() != audio[cursor:stop].tobytes():
            raise ValueError("Native sentence samples changed")
        segments.append({
            "text": _sha(call.sentence.encode()), "words": len(call.sentence.split()),
            "frames": len(raw), "pcm": _pcm(raw), "leading_zeros": int(np.argmax(raw != 0)),
        })
        cursor = stop
        if i + 1 < len(sentences):
            if audio[cursor:cursor + GAP].tobytes() != bytes(GAP * 4):
                raise ValueError("Changed native silence")
            cursor += GAP
    if cursor != len(audio):
        raise ValueError("Unexpected samples after the native reply")
    releases = [w.released - start for w in works if w.released is not None]
    if len(releases) != len(queue):
        raise ValueError("Unaccounted audio release")
    underrun = 0
    available = releases[0]
    for chunk, at in zip(queue, releases, strict=True):
        underrun += max(0, at - available)
        available = max(available, at) + len(chunk) * 10**9 // SAMPLE_RATE
    leading = int(np.argmax(audio != 0))
    return {
        "segments": segments, "pcm": _pcm(audio), "frames": len(audio),
        "leading_zeros": leading, "nonzero": int(np.count_nonzero(audio)),
        "peak": float(np.max(np.abs(audio))), "rms": float(np.sqrt(np.mean(audio.astype("d") ** 2))),
        "release_ns": releases, "first_nonzero_ready_ns": releases[0],
        "projected_first_nonzero_ns": releases[0] + leading * 10**9 // SAMPLE_RATE,
        "projected_stall_ns": underrun,
    }


class _Revoked(Exception):
    pass


class _Request:
    def __init__(self, session, mode, turn):
        self.session = session
        self.turn = turn
        self.mode = mode
        self.observed = []
        self.steps = []
        self.works = []
        self.queue = []
        self.sentences = ()
        self.proposal = None
        self.first_repeat = None
        self.repeats = 0
        self.native = {"status": "revoked", "phrases": 0}
        self.text = None
        self.terminal = None

    def _submit(self, text, preview=False):
        work = _Work(text, preview)
        if not self.turn._launch(self.session.pool, self.session.voice, work):
            return False
        self.works.append(work)
        return True

    def _events(self, stream):
        detector = FirstSentence(self.session.agent.vocab) if self.mode == "preview" else None
        triples = set()
        try:
            while True:
                if not self.turn._current():
                    raise _Revoked
                begin = perf_counter_ns()
                try:
                    event = next(stream)
                except StopIteration:
                    return
                self.steps.append((begin, perf_counter_ns()))
                token = _event(event, len(self.steps) - 1)
                self.terminal = event.finish_reason
                if not event.is_stop and len(self.observed) >= 2:
                    triple = (*self.observed[-2:], token)
                    if triple in triples:
                        self.repeats += 1
                        if self.first_repeat is None:
                            self.first_repeat = len(self.steps)
                            self.turn._discard()
                    triples.add(triple)
                if event.finish_reason == "length":
                    self.turn._discard()
                if (
                    detector is not None and self.proposal is None and not self.repeats
                    and event.finish_reason is None and self.turn._current()
                ):
                    self.proposal = detector.observe(token)
                    if self.proposal:
                        self._submit(self.proposal.sentence, preview=True)
                yield event
                if event.finish_reason:
                    return
        finally:
            if detector is not None:
                detector.cancel()

    def _decode(self, prompt, code):
        if not self.turn._current():
            return "cancelled"
        agent = self.session.agent
        with agent.generator.stream(prompt, code, STOPS, CAP) as stream:
            events = self._events(iter(stream))
            try:
                self.text = agent._consume(
                    events, self.observed, self.native, self.start / 1e9, self.turn._current, None
                )
            except _Revoked:
                return "cancelled"
            finally:
                events.close()
        if not self.turn._current():
            return "cancelled"
        status = self.native["status"]
        if status != "candidate":
            if status not in ("incomplete", "blocked") or self.text is not None:
                raise ValueError("Inconsistent final gate")
            return status
        if self.terminal != "stop" or not self.text or self.native["limited"]:
            raise ValueError("Missing terminal decision")
        if self.native["incomplete"]:
            return "incomplete"
        if self.repeats:
            return "repeated_trigram"
        self.sentences = native_sentences(self.text)
        cut = _head(self.text) if self.mode != "whole" else None
        if self.proposal and (
            len(self.sentences) < 2 or self.proposal.sentence != cut or cut != self.sentences[0]
        ):
            return "changed_head"
        if not self.sentences:
            return "empty"
        self.split = len(self.sentences) >= 2 and cut == self.sentences[0]
        return "accepted"

    def _deliver(self):
        pieces = self.sentences if self.split else (self.text,)
        for index, text in enumerate(pieces):
            if index == 0 and self.proposal:
                if not self.split or self.proposal.sentence != text:
                    raise ValueError("Changed speculative sentence")
            elif not self._submit(text):
                return "cancelled"
            work = self.turn._drain()
            if not self.turn._current():
                return "cancelled"
            if work is None or work.text != text or work.aborted.is_set():
                raise ValueError("Missing confirmed synthesis")
            _check(work.samples)
            if tuple(call.sentence for call in work.calls) != native_sentences(text):
                raise ValueError("Unexpected native synthesis calls")
            for call in work.calls:
                _check(call.samples)
            chunk = work.samples
            if index + 1 < len(pieces):
                chunk = np.concatenate((chunk, np.zeros(GAP, np.float32)))
            if not self.turn._release(work, chunk, self.queue):
                return "cancelled"
        return "accepted"

    def run(self, prompt, code):
        self.turn._claim()
        cpu = process_time_ns()
        self.start = perf_counter_ns()
        try:
            status = self._decode(prompt, code)
            decision = perf_counter_ns()
            if status == "accepted":
                status = self._deliver()
        finally:
            try:
                self.turn._discard()
            finally:
                self.turn._drain()
        end = perf_counter_ns()
        process_cpu = process_time_ns() - cpu
        for work in self.works:
            if work.released is None and work.discard is None:
                work.discard = end
        audio = _audio(self.queue, self.works, self.sentences, self.start)
        if status == "accepted" and (not audio or len(audio["segments"]) != len(self.sentences)):
            raise ValueError("Incomplete accepted audio")
        if audio and (status not in ("accepted", "cancelled") or self.start + audio["release_ns"][0] < decision):
            raise ValueError("Premature speech release")
        return {
            "mode": self.mode, "status": status, "native_status": self.native["status"],
            "prompt": _ids(prompt), "code": code, "tokens": _ids(self.observed),
            "generated": len(self.observed), "terminal": self.terminal,
            "text": _sha(self.text.encode()) if self.text else None,
            "repeats": self.repeats, "first_repeat_at": self.first_repeat,
            "offer_after": self.proposal.after_ids if self.proposal else None,
            "decision_ns": decision - self.start, "wall_ns": end - self.start, "cpu_ns": process_cpu,
            "steps_ns": [[a - self.start, b - self.start] for a, b in self.steps],
            "decoder_step_ns": sum(b - a for a, b in self.steps),
            "first_id_ns": self.steps[0][1] - self.start if self.steps else None,
            "work": [self._cost(w) for w in self.works], "audio": audio,
        }

    def _cost(self, work):
        calls = work.calls
        overlap = sum(
            max(0, min(end, call.end) - max(start, call.start))
            for start, end in self.steps for call in calls
        )
        return {
            "preview": work.preview, "released": work.released is not None,
            "issued_ns": work.issued - self.start,
            "calls_ns": [[c.start - self.start, c.end - self.start] for c in calls],
            "start_ns": work.start - self.start if work.start else None,
            "end_ns": work.end - self.start if work.end else None,
            "discard_ns": work.discard - self.start if work.discard else None,
            "wall_ns": work.end - work.start, "thread_cpu_ns": work.cpu,
            "creates": len(calls), "create_ns": sum(c.end - c.start for c in calls),
            "generated_frames": sum(len(c.samples) for c in calls if c.samples is not None),
            "decoder_overlap_ns": overlap,
        }


class OnsetSession:
    def __init__(self, generator, vocab, voice):
        if (
            SAMPLE_RATE != 24000 or GAP != 4320 or CAP != 192
            or not set(STOPS).issubset(vocab.all_special_ids)
            or not isinstance(voice, OnsetKokoro)
        ):
            raise ValueError("Unexpected speech or token configuration")
        self.agent = ToneReplies(None, None, generator, None, vocab, STOPS, None, control="text")
        self.voice = voice
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="d39-voice")
        self._owner = Lock()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def warm(self):
        with self._owner:
            samples, rate = self.pool.submit(self.voice.synthesize, "Ready.", VoiceControls()).result()
            if rate != SAMPLE_RATE:
                raise ValueError("Unexpected warmup sample rate")
            _check(samples)

    def measure(self, prompt, code, mode, *, turn=None):
        if mode not in MODES or type(code) is not int or not 0 <= code < 4:
            raise ValueError("Invalid timing arm or cue code")
        if not self._owner.acquire(blocking=False):
            raise RuntimeError("One request at a time")
        try:
            return _Request(self, mode, turn if turn is not None else Revocation()).run(prompt, code)
        finally:
            self._owner.release()
