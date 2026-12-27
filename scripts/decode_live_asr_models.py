from __future__ import annotations

import sys
from threading import Event
from time import perf_counter_ns, process_time_ns

from inkling_duplex.speech import (
    INPUT_RATE,
    VAD_FRAME,
    RecognizedSpeech,
    WhisperWordRecognizer,
    recognize_speech,
)

if __package__:
    from . import decode_live_asr_assets as assets
else:
    import decode_live_asr_assets as assets


def compact_frames(samples):
    seconds = (samples + INPUT_RATE - 1) // INPUT_RATE
    return min(3000, max(400, 100 * (seconds + 1)))


def compact_recognizer():
    from faster_whisper import WhisperModel
    from faster_whisper.utils import _MODELS

    from adaptive_s2s.asr import cached_model_path

    class CompactWhisper(WhisperModel):
        def transcribe(self, audio, **kwargs):
            self.frames = compact_frames(len(audio))
            return super().transcribe(audio, **kwargs)

        def encode(self, features):
            return super().encode(features[..., : self.frames])

    recognizer = WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    recognizer.asr._model = CompactWhisper(
        cached_model_path(_MODELS["base.en"]), device="cpu", compute_type="int8", local_files_only=True
    )
    return recognizer


def final_speech(out):
    if out is None or any(not r.is_complete for r in out.lines):
        raise ValueError("No final transcription")
    segment = " ".join(r.text.strip() for r in out.lines).strip()
    if any(r.text.strip() and not r.words for r in out.lines):
        return RecognizedSpeech(segment, ())
    words = tuple(
        (w.word.strip(), float(w.start), float(w.end))
        for r in out.lines
        for w in r.words or ()
        if w.word.strip()
    )
    return RecognizedSpeech(" ".join(w[0] for w in words) or segment, words)


class MoonshineTurn:
    def __init__(self, engine):
        self._stream = engine.create_stream(update_interval=1.0)
        try:
            self._stream.start()
        except Exception:
            self.cancel()
            raise

    def push(self, audio16):
        if self._stream is None:
            raise RuntimeError("No active speech turn")
        try:
            if audio16.ndim != 1 or audio16.dtype.kind != "f":
                raise ValueError("Expected mono float samples at 16 kHz")
            self._stream.add_audio(audio16.tolist(), sample_rate=INPUT_RATE)
        except Exception:
            self.cancel()
            raise

    def cancel(self):
        if self._stream is not None:
            stream, self._stream = self._stream, None
            stream.close()

    def finish(self):
        if self._stream is None:
            raise RuntimeError("No active speech turn")
        try:
            return final_speech(self._stream.stop())
        finally:
            self.cancel()


class Moonshine:
    def __init__(self, stream, options):
        if str(assets.API) not in sys.path:
            sys.path.insert(0, str(assets.API))
        from moonshine_voice.moonshine_api import ModelArch
        from moonshine_voice.transcriber import Transcriber

        self.engine = Transcriber(str(assets.MODEL), ModelArch(assets.ARCH), options=options)
        self.stream = stream
        self.paced = False
        self.cached = None

    def close(self):
        self.cached = None
        self.engine.close()

    def begin(self):
        return MoonshineTurn(self.engine)

    def feed(self, audio):
        start = perf_counter_ns()
        stream = self.begin()
        waiter = Event()
        cursor = perf_counter_ns() - start
        peak = cursor
        arrival = 0
        try:
            for i in range(0, len(audio), VAD_FRAME):
                block = audio[i : i + VAD_FRAME]
                arrival = (i + len(block)) * 1_000_000_000 // INPUT_RATE
                if self.paced:
                    due = start + arrival - perf_counter_ns()
                    if due > 0:
                        waiter.wait(due / 1e9)
                t = perf_counter_ns()
                stream.push(block)
                elapsed = perf_counter_ns() - t
                cursor = max(cursor, arrival) + elapsed
                peak = max(peak, cursor - arrival)
            self.last_arrival_ns = start + arrival
            self.debt_ns = cursor - arrival
            self.max_debt_ns = peak
            self.flush_start_ns = perf_counter_ns()
            return stream.finish()
        finally:
            stream.cancel()

    def words(self, audio):
        self.cached = None
        speech = (
            self.feed(audio)
            if self.stream
            else final_speech(self.engine.transcribe_without_streaming(audio.tolist(), INPUT_RATE))
        )
        if not speech.words:
            self.cached = (audio.tobytes(), speech.text)
        return list(speech.words)

    def transcribe(self, audio):
        if self.cached is None or audio.tobytes() != self.cached[0]:
            words = self.words(audio)
            if words:
                return " ".join(w[0] for w in words)
        cached, self.cached = self.cached, None
        return cached[1]


def recognizer(arm, options):
    if arm in ("live", "default"):
        return WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    if arm == "compact":
        return compact_recognizer()
    if arm in ("moon", "feed"):
        return Moonshine(arm == "feed", options)
    raise ValueError("Unknown recognizer")


def measure(model, audio, *, paced=False):
    stream = isinstance(model, Moonshine) and model.stream
    if paced and not stream:
        raise ValueError("Pacing requires a streaming recognizer")
    if stream:
        model.paced = paced
    cpu = process_time_ns()
    started = perf_counter_ns()
    result = recognize_speech(model, audio, numeric_spacing=False)
    finished = perf_counter_ns()
    cpu = process_time_ns() - cpu
    elapsed = finished - started
    timing = {"wall": elapsed, "cpu": cpu, "ready": elapsed, "flush": elapsed, "tail": 0, "max_backlog": 0}
    if stream:
        flush = finished - model.flush_start_ns
        tail = model.flush_start_ns - model.last_arrival_ns if paced else model.debt_ns
        timing.update(ready=tail + flush, flush=flush, tail=tail, max_backlog=model.max_debt_ns)
    return result, {k: round(v / 1e6, 6) for k, v in timing.items()}
