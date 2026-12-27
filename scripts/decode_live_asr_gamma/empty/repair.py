from __future__ import annotations

import math
from time import perf_counter_ns


def bounds(scores, samples):
    if not 0 < samples <= 96000 or len(scores) != (samples + 511) // 512:
        raise ValueError("Voice activity must cover exactly one bounded turn")
    longest = current = 0
    active = []
    for i, value in enumerate(scores):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid voice probability")
        if value >= 0.5:
            active.append(i)
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    if longest < 4 or max(scores) < 0.7:
        return None
    start = max(0, (active[0] - 4) * 512)
    stop = min(samples, (active[-1] + 5) * 512)
    return start, stop, (start - stop) % 2560


def speech_slice(frames, voice):
    import numpy as np

    audio = np.concatenate(frames, dtype=np.float32)
    voice.reset()
    padded = np.pad(audio, (0, -len(audio) % 512))
    scores = [voice.feed(frame) for frame in padded.reshape(-1, 512)]
    region = bounds(scores, len(audio))
    if region is None:
        return None, None
    begin, end, padding = region
    return np.pad(audio[begin:end], (0, padding)), region


def final_once(engine, pcm):
    from decode_live_asr_models import final_speech

    stream = engine.create_stream(update_interval=30.0)
    try:
        stream.start()
        stream.add_audio(pcm.tolist(), sample_rate=16000)
        return final_speech(stream.stop())
    finally:
        stream.close()


class Decoder:
    def __init__(self, decoder, voice, signature):
        self.decoder = decoder
        self.voice = voice
        self.signature = signature
        self.record = None

    def begin(self):
        self.record = {
            "passes": 0, "partial_text": False, "final_lines": None, "complete_lines": None,
            "original": None, "blank": None, "route": "pending", "crop": None,
            "voice_ms": 0, "retry_ms": 0,
        }
        return Turn(self, self.decoder.begin())

    def close(self):
        self.decoder.close()


class Turn:
    def __init__(self, owner, base):
        self.owner = owner
        self.record = owner.record
        self.base = base
        self.frames = []
        self.ending = False
        self.stream = base._stream
        self.update = self.stream.update_transcription
        self.stream.update_transcription = self.observe

    def observe(self, *args, **kwargs):
        transcript = self.update(*args, **kwargs)
        lines = transcript.lines
        if self.ending:
            self.record.update(final_lines=len(lines), complete_lines=sum(x.is_complete for x in lines))
        else:
            self.record["passes"] += 1
            self.record["partial_text"] |= any(x.text.strip() for x in lines)
        return transcript

    def push(self, frame):
        self.base.push(frame)
        if self.owner.voice is not None:
            self.frames.append(frame.copy())

    def cancel(self):
        self.frames.clear()
        if self.stream is not None:
            del self.stream.update_transcription
            self.stream = self.update = None
        self.base.cancel()

    def finish(self):
        self.ending = True
        first = self.base.finish()
        text = " ".join(first.text.split())
        self.record.update(blank=not text, original=self.owner.signature(text), route="original")
        if text or self.owner.voice is None:
            return first
        begin = perf_counter_ns()
        pcm, crop = speech_slice(self.frames, self.owner.voice)
        ready = perf_counter_ns()
        self.record.update(voice_ms=(ready - begin) / 1e6, crop=crop, route="no_voice")
        if pcm is None:
            return first
        self.record["route"] = "retry"
        result = final_once(self.owner.decoder.engine, pcm)
        self.record.update(retry_ms=(perf_counter_ns() - ready) / 1e6)
        if not result.text.strip():
            self.record["route"] = "retry_blank"
            return first
        self.record["route"] = "retry_text"
        return result
