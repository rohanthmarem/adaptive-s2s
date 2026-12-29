from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from numbers import Real
from threading import Condition, Thread
from time import perf_counter
from typing import Literal

import numpy as np


SAMPLE_RATE = 24_000
MAX_PHRASES = 192


@dataclass(frozen=True, slots=True)
class Delivered:
    samples: np.ndarray
    metrics: dict[str, int | float | bool | None]


def _copy_pcm(audio):
    if (
        not isinstance(audio, np.ndarray)
        or np.ma.isMaskedArray(audio)
        or audio.dtype != np.float32
        or audio.ndim != 1
        or not audio.size
        or not np.isfinite(audio).all()
    ):
        raise ValueError("Expected finite nonempty mono float32 PCM")
    return np.array(audio, copy=True)


class _Delivery:
    def __init__(self, current, mode):
        self.start = perf_counter()
        self.owner = current
        self.mode = mode
        self.changed = Condition()
        self.pending = deque()
        self.errors = []
        self.closed = self.rendering = self.cancelled = self.backpressure = False
        self.count = self.synth_count = 0
        self.first_offer = self.first_elapsed = self.first_submit = None
        self.first_synth = self.first_pcm = self.first_nonzero = self.generation = None
        self.synthesis_s = 0.0

    def elapsed(self):
        return perf_counter() - self.start

    def _owned(self):
        if self.errors or self.cancelled:
            return False
        try:
            if self.owner():
                return True
        except BaseException as exc:
            self.errors.append(exc)
        else:
            self.cancelled = True
        self.changed.notify()
        return False

    def current(self):
        with self.changed:
            return not self.closed and self._owned()

    def submit(self, phrase: str, elapsed_seconds: float) -> bool:
        with self.changed:
            if self.closed or not self._owned():
                return False
            if self.count >= MAX_PHRASES:
                self.cancelled = self.backpressure = True
                self.changed.notify()
                return False
            if not isinstance(phrase, str) or not phrase.strip() or "\ufffd" in phrase:
                raise ValueError("Expected a nonempty stable phrase")
            if (
                not isinstance(elapsed_seconds, Real)
                or isinstance(elapsed_seconds, bool)
                or not math.isfinite(elapsed_seconds)
                or elapsed_seconds < 0
            ):
                raise ValueError("Expected nonnegative finite elapsed seconds")
            if not self.count:
                self.first_offer = self.elapsed()
                self.first_elapsed = float(elapsed_seconds)
            self.pending.append(phrase)
            self.count += 1
            if self.mode != "delayed":
                if self.first_submit is None:
                    self.first_submit = self.elapsed()
                self.changed.notify()
            return True

    def _ready(self):
        ready = self.mode != "delayed" and bool(self.pending)
        return self.closed or self.cancelled or bool(self.errors) or ready

    def _consume(self, voice, chunks):
        try:
            while True:
                with self.changed:
                    self.changed.wait_for(self._ready)
                    if not self.pending or not self._owned():
                        return
                    phrase = self.pending.popleft()
                    self.rendering = True
                    self.synth_count += 1
                    began = self.elapsed()
                    if self.first_synth is None:
                        self.first_synth = began
                audio = voice.synthesize(phrase)
                ended = self.elapsed()
                with self.changed:
                    self.rendering = False
                    self.synthesis_s += ended - began
                    if not self._owned():
                        return
                chunk = _copy_pcm(audio)
                chunks.append(chunk)
                if self.first_pcm is None:
                    self.first_pcm = ended
                if self.first_nonzero is None and chunk.any():
                    self.first_nonzero = ended
        except BaseException as exc:
            with self.changed:
                self.rendering = False
                self.errors.append(exc)

    def _generate(self, provider, turn):
        if not self.current():
            return
        if self.mode == "complete":
            result = provider(turn, self.current)
            self.generation = self.elapsed()
            if result is not None:
                self.submit(result, self.generation)
        else:
            result = provider.deliver_phrases(turn, self.current, self.submit)
            self.generation = self.elapsed()
            if result is not None:
                raise ValueError("Phrase delivery must return None")

    def _shutdown(self, worker, voice):
        with self.changed:
            self.closed = True
            active = self._owned()
            if active and self.mode == "delayed" and self.pending:
                self.first_submit = self.elapsed()
            self.changed.notify()
        try:
            while active:
                worker.join(timeout=0.05)
                if not worker.is_alive():
                    return
                with self.changed:
                    active = self._owned()
            with self.changed:
                interrupt = self.rendering
            if interrupt and callable(cancel := getattr(voice, "cancel", None)):
                cancel()
        except BaseException as exc:
            with self.changed:
                self.errors.append(exc)
        finally:
            worker.join()

    def run(self, provider, turn, voice, chunks):
        worker = Thread(target=self._consume, args=(voice, chunks), name="inkling-phrase-delivery")
        worker.start()
        try:
            self._generate(provider, turn)
        except BaseException as exc:
            with self.changed:
                self.errors.append(exc)
        finally:
            self._shutdown(worker, voice)
            self.pending.clear()

    def result(self, chunks):
        if chunks and not self.cancelled and not self.errors:
            samples = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        else:
            samples = np.empty(0, np.float32)
        with self.changed:
            if not self._owned():
                samples = np.empty(0, np.float32)
        if self.errors:
            failures, self.errors = self.errors, []
            if len(failures) == 1:
                raise failures[0]
            raise BaseExceptionGroup("Multiple failures during phrase delivery", failures)

        return Delivered(samples, {
            "sample_rate": SAMPLE_RATE,
            "first_offer_s": self.first_offer,
            "first_elapsed_s": self.first_elapsed,
            "first_submit_s": self.first_submit,
            "first_synth_s": self.first_synth,
            "first_pcm_s": self.first_pcm,
            "first_nonzero_pcm_s": self.first_nonzero,
            "generation_s": self.generation,
            "synthesis_s": self.synthesis_s,
            "wall_s": self.elapsed(),
            "phrase_count": self.count,
            "synth_count": self.synth_count,
            "cancelled": self.cancelled,
            "backpressure": self.backpressure,
        })


def speak(
    provider, turn, voice, current, *, mode: Literal["early", "delayed", "complete"] = "early"
) -> Delivered:
    if mode not in ("early", "delayed", "complete"):
        raise ValueError("Expected early, delayed or complete delivery")
    delivery = _Delivery(current, mode)
    chunks = []
    try:
        if delivery.current():
            delivery.run(provider, turn, voice, chunks)
        return delivery.result(chunks)
    finally:
        with delivery.changed:
            delivery.closed = True
            delivery.owner = None
