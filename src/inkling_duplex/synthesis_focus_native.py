from __future__ import annotations

import math
from dataclasses import dataclass, field
from threading import Event, Lock

import numpy as np

from .synthesis_focus import PEAK_CEILING, RATE, WordSpan, WordTarget, _peak, apply_focus
from .synthesis_focus_kokoro import PAUSE, SAMPLES_PER_TOKEN_FRAME, SEPARATORS, WORD, _nucleus


@dataclass(frozen=True)
class NativeShape:
    semitones: float
    energy_db: float
    frames: int

    def __post_init__(self):
        if (
            type(self.frames) is not int or not 0 <= self.frames <= 3
            or not 0 <= self.semitones <= 6 or not 0 <= self.energy_db <= 5
        ):
            raise ValueError("Unsupported Kokoro word control")


OFF = NativeShape(0, 0, 0)
STANDARD = NativeShape(3.5, 2.5, 1)
JOINED = {
    "the": {
        "in": "ɪn", "on": "ɔn", "of": "ʌv", "for": "fɚ", "with": "wɪð", "from": "fɹʌm",
    },
    "a": {"at": "æɾ", "of": "əv", "for": "fɚɹ"},
    "an": {"of": "əv", "for": "fɚɹ"},
}
ARTICLES = {"the": ("ðə", "ðɪ"), "a": ("ə",), "an": ("ən",)}


def spellings(text):
    result = []
    for piece in text.split():
        match = WORD.fullmatch(piece)
        if not match:
            return ()
        word = match.group(1).replace("’", "'")
        if len(word) > 1 and word.isupper():
            return ()
        result.append(word)
    return tuple(result)


def phone_words(text: str, phones: str) -> tuple[WordSpan, ...]:
    names = spellings(text)
    if not names:
        return ()
    spans = []
    pos = 0
    while pos < len(phones):
        if phones[pos] in SEPARATORS:
            pos += 1
            continue
        index = len(spans)
        if index >= len(names):
            return ()
        start = pos
        while pos < len(phones) and phones[pos] not in SEPARATORS:
            pos += 1
        cuts = [pos]
        if index + 1 < len(names):
            article = names[index + 1].lower()
            prefix = JOINED.get(article, {}).get(names[index].lower())
            if prefix and phones[start:pos] in (prefix + end for end in ARTICLES[article]):
                cuts.insert(0, start + len(prefix))
        for end in cuts:
            nucleus = _nucleus([(phones[j], j, j + 1) for j in range(start, end)])
            spans.append(WordSpan(names[len(spans)], start, end, *nucleus))
            start = end
    return tuple(spans) if len(spans) == len(names) else ()


def controls(size: int, word: WordSpan | None, shape: NativeShape):
    frames = np.zeros(size + 2, np.int64)
    edges = np.zeros(4, np.int64)
    if word is None:
        shape = OFF
    else:
        if not 0 <= word.start <= word.vowel_start < word.vowel_end <= word.end <= size:
            raise ValueError("Invalid nucleus or word bounds")
        edges[:] = word.start, word.vowel_start, word.vowel_end, word.end
        frames[word.vowel_start + 1] = shape.frames
    return dict(
        focus_frames=frames, focus_edges=edges,
        focus_pitch=np.array([shape.semitones * math.log(2) / 12], np.float32),
        focus_norm=np.array([shape.energy_db * math.log(10) / 20], np.float32),
    )


def word_clock(words, durations, head, stop, offset=0):
    if durations.ndim != 1 or durations.dtype != np.int64 or np.any(durations < 1):
        raise ValueError("Invalid Kokoro token durations")
    edges = np.cumsum(durations) * SAMPLES_PER_TOKEN_FRAME
    if not 0 <= head < stop <= edges[-1] or any(w.end >= len(edges) - 1 for w in words):
        raise ValueError("Invalid Kokoro word clock")
    at = (np.clip(edges, head, stop) - head + offset).tolist()
    result = tuple(
        WordSpan(w.text, at[w.start], at[w.end], at[w.vowel_start], at[w.vowel_end]) for w in words
    )
    return result if all(w.start < w.end for w in result) else ()


@dataclass(frozen=True)
class NativeResult:
    audio: np.ndarray
    words: tuple[WordSpan, ...]
    status: str
    calls: int = 0
    frames: int = 0
    attenuation_db: float = 0.0


@dataclass
class _Request:
    target: WordTarget | None
    mode: str
    shape: NativeShape
    status: str
    offset: int = 0
    calls: int = 0
    processed: int = 0
    frames: int = 0
    complete: bool = True
    words: list[WordSpan] = field(default_factory=list)

    def select(self, words, count):
        index = self.target.index - self.processed if self.target else -1
        self.processed += count
        if not words:
            self.complete = False
            return None
        if not 0 <= index < len(words):
            return None
        word = words[index]
        if word.text.casefold() != self.target.text.replace("’", "'").casefold():
            self.status = "wrong_target"
            return None
        if word.vowel_start == word.vowel_end:
            self.status = "no_nucleus"
            return None
        self.status = self.mode
        if self.mode == "native":
            self.frames = self.shape.frames
            return word
        return word if self.mode == "sham" else None


class _NativeModel:
    def __init__(self, model):
        self.model = model
        self.request = None

    def create(self, text, *, voice, speed, lang):
        from kokoro_onnx.trim import trim

        req = self.request
        if req is None:
            raise RuntimeError("A native Kokoro call needs an active render")
        base = self.model
        style, _, batches = base._prepare(text, voice, speed, lang, False, 0.25, 0.1)
        words = phone_words(text, batches[0][0]) if len(batches) == 1 else ()
        selected = req.select(words, len(text.split()))
        if req.offset:
            req.offset += PAUSE
        clips = []
        for phones, pause in batches:
            ids = base.tokenizer.tokenize(phones)
            if len(ids) != len(phones) or not ids:
                raise ValueError("Unexpected change to Kokoro tokenization")
            feed = controls(len(ids), selected, req.shape if req.mode == "native" else OFF)
            feed.update(
                tokens=np.array([[0, *ids, 0]], np.int64),
                style=np.asarray(base._style_for(style, len(ids)), np.float32),
                speed=np.array([speed], np.float32),
            )
            audio, durations = base.sess.run(None, feed)
            req.calls += 1
            if durations.shape != (len(ids) + 2,) or len(audio) != SAMPLES_PER_TOKEN_FRAME * durations.sum():
                raise ValueError("Inconsistent Kokoro duration clock")
            clip, (start, stop) = trim(audio)
            if words:
                timed = word_clock(words, durations, int(start), int(stop), req.offset)
                req.complete &= bool(timed)
                req.words.extend(timed)
            if pause:
                clip = np.concatenate((clip, np.zeros(int(RATE * pause), clip.dtype)))
            req.offset += len(clip)
            clips.append(clip)
        return clips[0] if len(clips) == 1 else np.concatenate(clips), RATE


class NativeVoice:
    def __init__(self, voice):
        self.voice = voice
        self._model = _NativeModel(voice.tts._load())
        voice.tts._model = self._model
        self._cancel = Event()
        self._state = Lock()
        self._render = Lock()

    def cancel(self):
        with self._state:
            self._cancel.set()
            self.voice.cancel()
            self._cancel = Event()

    def render(self, text, style=None, *, target=None, shape=STANDARD, mode="native", is_current=None):
        if mode not in {"native", "level", "sham"}:
            raise ValueError(f"Unknown native focus mode {mode!r}")
        with self._state:
            marker = self._cancel

        def stale():
            return marker.is_set() or (is_current is not None and not is_current())

        cancelled = NativeResult(np.empty(0, np.float32), (), "cancelled")
        with self._render:
            if stale():
                return cancelled
            status = "neutral"
            if target is not None:
                status = "unaligned"
                if type(target.index) is not int or not 0 <= target.index < len(text.split()):
                    target, status = None, "wrong_target"
                elif not spellings(text):
                    target = None
            request = _Request(target, mode, shape, status)
            self._model.request = request
            try:
                audio = self.voice.synthesize(text, style=style)
            finally:
                self._model.request = None
            if stale() or not len(audio):
                return cancelled
            if len(audio) != request.offset:
                raise ValueError("Unexpected pauses in the synthesized phrase")
            spans = tuple(request.words) if request.complete else ()
            status = request.status
            attenuation = 0.0
            if status == "level":
                edited = apply_focus(audio, spans, target, mode="level")
                audio, status = edited.audio, edited.status
            if status == "native":
                peak = _peak(audio)
                if peak > PEAK_CEILING:
                    attenuation = 20 * math.log10(peak / PEAK_CEILING)
                    audio = audio * np.float32(PEAK_CEILING / peak)
            if stale():
                return cancelled
            return NativeResult(audio, spans, status, request.calls, request.frames, attenuation)

    def synthesize(self, text, style=None, *, target=None, shape=STANDARD):
        return self.render(text, style, target=target, shape=shape).audio
