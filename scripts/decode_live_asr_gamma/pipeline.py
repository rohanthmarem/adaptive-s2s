from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from decode_live_asr_models import Moonshine
from v6_note_alignment import lexical

from adaptive_s2s.tick_alignment import WINDOW, TickAlignment
from inkling_duplex.speech import INPUT_RATE, RecognizedSpeech


class Pronunciation(NamedTuple):
    surfaces: tuple[str, ...]
    labels: tuple[str, ...]
    ends: tuple[int, ...]


class Final(NamedTuple):
    speech: RecognizedSpeech
    status: str


def pronounced(text):
    surfaces, labels, ends, prefix = [], [], [], []
    for chunk in text.split():
        pieces = lexical(chunk)
        if not pieces:
            if any(c.isalnum() for c in chunk):
                return None
            if surfaces:
                surfaces[-1] += " " + chunk
            else:
                prefix.append(chunk)
            continue
        surfaces.append(" ".join([*prefix, chunk]))
        prefix.clear()
        labels.extend(pieces)
        ends.append(len(labels))
    if not surfaces:
        return None
    return Pronunciation(tuple(surfaces), tuple(labels), tuple(ends))


def place(plan, spans, duration):
    if len(spans) != len(plan.labels):
        return None
    last = 0
    for a, b in spans:
        if not last <= a < b <= duration or not math.isfinite(b):
            return None
        last = b
    words = []
    start = 0
    for surface, end in zip(plan.surfaces, plan.ends, strict=True):
        words.append((surface, float(spans[start][0]), float(spans[end - 1][1])))
        start = end
    return RecognizedSpeech(" ".join(plan.surfaces), tuple(words))


def retime(head, hidden, text, duration):
    missing = RecognizedSpeech(text, ())
    if not text:
        return Final(missing, "empty")
    if duration > WINDOW:
        return Final(missing, "over_window")
    if hidden is None or not len(hidden):
        return Final(missing, "no_ticks")
    plan = pronounced(text)
    if not plan:
        return Final(missing, "unsupported")
    spans = head.align(hidden, plan.labels, duration)
    if spans is None:
        return Final(missing, "no_path")
    result = place(plan, spans, duration)
    if result is None:
        return Final(missing, "invalid")
    if result.text != text:
        raise ValueError("Alignment changed final text")
    return Final(result, "ok")


class StreamingASR:
    def __init__(self, decoder, runtime=None, head=None):
        if (runtime is None) != (head is None):
            raise ValueError("A timing head requires its encoder")
        self.decoder = decoder
        self.runtime = runtime
        self.head = head
        self.active = None

    @classmethod
    def load(
        cls,
        *,
        native_times=False,
        clock=True,
        bundle=Path("out/encoder_v6/gamma232"),
        head_path=Path("out/encoder_v6/alignment/fit_gamma232/ami.npz"),
    ):
        head = runtime = None
        if clock:
            from adaptive_s2s.affect_runtime import AffectRuntime
            from adaptive_s2s.word_focus import encoder_digest

            head = TickAlignment.load(head_path, encoder_digest(bundle))
            runtime = AffectRuntime.load(bundle)
        decoder = Moonshine(
            True, {"ort_providers": "CPU", "word_timestamps": native_times, "vad_threshold": 0.0}
        )
        return cls(decoder, runtime, head)

    def begin(self):
        if self.decoder is None or self.active is not None:
            raise RuntimeError("Expected an idle streaming recognizer")
        self.active = Turn(self)
        return self.active

    def close(self):
        if self.active is not None:
            self.active.cancel()
        if self.decoder is not None:
            self.decoder.close()
            self.decoder = None
            self.runtime = None
            self.head = None


class Turn:
    def __init__(self, owner):
        self.owner = owner
        self.features = owner.runtime.stream() if owner.runtime is not None else None
        self.samples = 0
        self.tail = np.empty(0, np.float32)
        self.text = None
        self.native_intervals = 0
        self.decoder = owner.decoder.begin()

    def check(self):
        if self is not self.owner.active:
            raise RuntimeError("Inactive speech turn")

    def push(self, audio16):
        self.check()
        if self.text is not None:
            raise RuntimeError("Received audio after finalization")
        try:
            if (
                audio16.ndim != 1
                or audio16.dtype.kind != "f"
                or not len(audio16)
                or not np.isfinite(audio16).all()
            ):
                raise ValueError("Expected finite mono 16 kHz float audio")
            self.samples += len(audio16)
            if self.samples > WINDOW * INPUT_RATE:
                self.features = None
            if self.features is not None:
                chunk = np.concatenate((self.tail, audio16), dtype=np.float32)
                stop = len(chunk) // 1280 * 1280
                if stop:
                    self.features.push(chunk[:stop])
                self.tail = chunk[stop:].copy()
            self.decoder.push(audio16)
        except Exception:
            self.cancel()
            raise

    def finish_text(self):
        self.check()
        if self.text is None:
            try:
                raw = self.decoder.finish()
                self.text = " ".join(raw.text.split())
                self.native_intervals = len(raw.words)
            except Exception:
                self.cancel()
                raise
        return self.text

    def finish(self):
        self.check()
        try:
            text = self.finish_text()
            if self.owner.head is None:
                return Final(RecognizedSpeech(text, ()), "text_only")
            hidden = None
            if self.features is not None and self.features.segments:
                hidden = np.concatenate([np.asarray(x[0], np.float32) for x in self.features.segments])
                if len(hidden) != self.samples // 1280:
                    raise ValueError("Missing completed gamma ticks")
            return retime(self.owner.head, hidden, text, self.samples / INPUT_RATE)
        finally:
            self.cancel()

    def cancel(self):
        if self is self.owner.active:
            self.owner.active = None
            self.features = None
            self.tail = None
            self.text = None
            self.decoder.cancel()
