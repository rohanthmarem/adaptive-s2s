from __future__ import annotations

import re
from importlib import import_module
from threading import Event, Lock

import numpy as np

from adaptive_s2s.config import DEFAULT_POLICY
from adaptive_s2s.tts import SENTENCE_GAP
from .synthesis_focus import RATE, FocusResult, WordSpan, WordTarget, apply_focus

SAMPLES_PER_TOKEN_FRAME = 600
PAUSE = round(RATE * DEFAULT_POLICY.base_pause_ms / 1000)
WORD = re.compile(r"""["'(“‘]*([a-zA-Z]+(?:['’][a-zA-Z]+)*)[,;:.!?"')”’]*""")
SEPARATORS = frozenset(" ;:,.!?—…\"()“”")
VOWELS = frozenset("aeiouɑɐɒæɔəɚɛɜɨɪɯøœʊʌɤᵻ")


def _nucleus(phones):
    first = next((i for i, (p, _, _) in enumerate(phones) if p == "ˈ"), None)
    candidates = []
    for i, (p, start, end) in enumerate(phones):
        if p in VOWELS or p in "ː̃" and candidates:
            if candidates and candidates[-1][1] == start:
                candidates[-1] = (candidates[-1][0], end, candidates[-1][2])
            elif p in VOWELS:
                candidates.append((start, end, i))
    if not candidates:
        return phones[0][1], phones[0][1]
    if first is not None:
        for start, end, index in candidates:
            if index > first:
                return start, end
    return max(candidates, key=lambda item: item[1] - item[0])[:2]


def _sentence(text, event, origin, symbols):
    spellings = []
    for token in text.split():
        match = WORD.fullmatch(token)
        if not match:
            return ()
        word = match.group(1)
        if len(word) > 1 and word.isupper():
            return ()
        spellings.append(word.replace("’", "'"))
    ids, duration = event["tokens"], event["durations"]
    if (
        len(ids) < 3 or len(ids) != len(duration) or ids[0] != 0 or ids[-1] != 0
        or any(type(d) is not int or d < 1 for d in duration)
        or 2 * sum(duration) != event["frames"]
        or not 0 <= event["trim_head"] < event["trim_end"] <= sum(duration) * SAMPLES_PER_TOKEN_FRAME
    ):
        return ()
    head, stop = event["trim_head"], event["trim_end"]
    offset = duration[0] * SAMPLES_PER_TOKEN_FRAME
    groups, phones = [], []
    for token, frames in zip(ids[1:-1], duration[1:-1], strict=True):
        p = symbols.get(token)
        if p is None:
            return ()
        finish = offset + frames * SAMPLES_PER_TOKEN_FRAME
        if p in SEPARATORS:
            if phones:
                groups.append(phones)
                phones = []
        else:
            start = origin + max(head, min(stop, offset)) - head
            end = origin + max(head, min(stop, finish)) - head
            phones.append((p, start, end))
        offset = finish
    if phones:
        groups.append(phones)
    if len(groups) != len(spellings) or any(g[0][1] >= g[-1][2] for g in groups):
        return ()
    return tuple(
        WordSpan(word, group[0][1], group[-1][2], *_nucleus(group))
        for word, group in zip(spellings, groups, strict=True)
    )


def kokoro_words(text, audio, events, symbols) -> tuple[WordSpan, ...]:
    sentences = SENTENCE_GAP.split(text.strip())
    if len(events) != len(sentences):
        return ()
    words = []
    offset = 0
    for sentence, event in zip(sentences, events, strict=True):
        if offset:
            if np.any(audio[offset:offset + PAUSE]):
                return ()
            offset += PAUSE
        part = _sentence(sentence, event, offset, symbols)
        if not part:
            return ()
        words.extend(part)
        offset += event["trim_end"] - event["trim_head"]
    return tuple(words) if offset == len(audio) else ()


class FocusVoice:
    def __init__(self, voice, stages, vocabulary):
        self.voice = voice
        self.stages = stages
        self.symbols = {v: k for k, v in vocabulary.items()}
        self._cancel = Event()
        self._state = Lock()
        self._render = Lock()

    def cancel(self):
        with self._state:
            self._cancel.set()
            self.voice.cancel()
            self._cancel = Event()

    def warm(self):
        import_module("parselmouth.praat")
        self.voice.warm()

    def render(self, text: str, style=None, *, target: WordTarget | None = None, is_current=None) -> FocusResult:
        with self._state:
            marker = self._cancel

        def stale():
            return marker.is_set() or (is_current is not None and not is_current())

        cancelled = FocusResult(np.empty(0, np.float32), (), "cancelled")
        with self._render:
            if stale():
                return cancelled
            self.stages.reset("full", None)
            audio = self.voice.synthesize(text, style=style)
            if stale() or not len(audio):
                return cancelled
            words = kokoro_words(text, audio, self.stages.events, self.symbols)
            result = apply_focus(audio, words, target)
            return cancelled if stale() else result

    def synthesize(self, text: str, style=None, *, target: WordTarget | None = None) -> np.ndarray:
        return self.render(text, style, target=target).audio
