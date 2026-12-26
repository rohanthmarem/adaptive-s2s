from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import soxr

RATE = 24000
GAIN_DB = 2.25
RISE_ST = 1.8
STRETCH = 0.18
MAX_EXTRA = RATE * 60 // 1000
PEAK_CEILING = 0.98
MIN_HZ = 70
MAX_HZ = 440
MODES = ("accent", "level", "length")


@dataclass(frozen=True)
class WordSpan:
    text: str
    start: int
    end: int
    vowel_start: int
    vowel_end: int

    def shifted(self, samples: int) -> WordSpan:
        return replace(
            self, start=self.start + samples, end=self.end + samples,
            vowel_start=self.vowel_start + samples, vowel_end=self.vowel_end + samples,
        )


@dataclass(frozen=True)
class WordTarget:
    index: int
    text: str


@dataclass(frozen=True)
class FocusResult:
    audio: np.ndarray
    words: tuple[WordSpan, ...]
    status: str
    added: int = 0
    gain_db: float = 0.0
    cycles: int = 0


def _pulses(audio, span):
    import parselmouth
    from parselmouth.praat import call

    margin = RATE * 60 // 1000
    left = max(0, span.start - margin)
    right = min(len(audio), span.end + margin)
    sound = parselmouth.Sound(audio[left:right], sampling_frequency=RATE)
    points = call(sound, "To PointProcess (periodic, cc)", MIN_HZ, MAX_HZ)
    if call(points, "Get number of points") < 7:
        return None
    times = call(points, "To Matrix").values[0]
    marks = np.rint(times * RATE - 0.5).astype(int) + left
    pad = RATE * 6 // 1000
    reach = RATE * 36 // 1000
    start = max(span.start + pad, span.vowel_start - reach)
    stop = min(span.end - pad, span.vowel_end + reach)
    marks = marks[(marks >= start) & (marks < stop)]
    if len(marks) < 7:
        return None
    periods = np.diff(marks)
    breaks = (periods < RATE / MAX_HZ) | (periods > RATE / MIN_HZ)
    breaks[1:] |= np.abs(np.diff(periods)) > 0.24 * periods[:-1]
    groups = np.split(marks, np.flatnonzero(breaks) + 1)
    best, longest = None, 0
    for group in groups:
        if len(group) < 7 or group[-1] - group[0] < RATE * 45 // 1000:
            continue
        overlap = min(group[-1], span.vowel_end) - max(group[0], span.vowel_start)
        if overlap > longest:
            best, longest = group, overlap
    return best


def _overlap_add(audio, marks, desired, rise):
    count = len(marks) - 1
    original = int(marks[-1] - marks[0])
    envelope = np.sin(np.pi * (np.arange(count) + 0.5) / count) ** 2
    phase = np.r_[0, np.cumsum(np.exp2((rise / 12) * envelope))]
    maximum = 1 + min(MAX_EXTRA / original, 0.4)
    ratio = min(maximum, 1 + desired / original)
    cycles = min(round(ratio * phase[-1]), int(maximum * phase[-1]))
    stretch = cycles / phase[-1]
    if stretch <= 1:
        return None
    grid = np.arange(cycles + 1)
    mapped = np.interp(grid, phase * stretch, marks - marks[0])
    output = np.rint(mapped * stretch).astype(int)
    indices = np.rint(np.interp(grid, phase * stretch, np.arange(count + 1))).astype(int)
    source = marks[indices]
    interval = np.repeat(np.arange(cycles), np.diff(output))
    offset = np.arange(output[-1]) - output[interval]
    period = output[interval + 1] - output[interval]
    a = source[interval] + offset
    b = source[interval + 1] + offset - period
    if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= len(audio):
        return None
    ramp = (0.5 - 0.5 * np.cos(np.pi * offset / period)).astype(np.float32)
    return audio[a] * (1 - ramp) + audio[b] * ramp


def _peak(audio):
    interpolated = soxr.resample(audio, RATE, RATE * 8)
    return max(float(np.max(np.abs(audio))), float(np.max(np.abs(interpolated))))


def _with_level(audio, word, changed, gain_db):
    margin = RATE * 20 // 1000
    before = audio[max(0, word.start - margin):word.start]
    after = audio[word.end:word.end + margin]
    taper = min(len(changed) // 3, RATE * 24 // 1000)
    mask = np.ones(len(changed), dtype=np.float32)
    mask[:taper] = np.sin(np.linspace(0, np.pi / 2, taper, dtype=np.float32)) ** 2
    mask[-taper:] = mask[:taper][::-1]
    for _ in range(2):
        adjusted = changed * (1 + mask * np.float32(10 ** (gain_db / 20) - 1))
        peak = _peak(np.concatenate((before, adjusted, after)))
        if peak <= PEAK_CEILING:
            return adjusted, gain_db
        gain_db = max(0.0, gain_db + 20 * np.log10((PEAK_CEILING - 0.01) / peak))
    return None


def apply_focus(
    audio: np.ndarray, words: tuple[WordSpan, ...], target: WordTarget | None = None, *,
    mode: Literal["accent", "level", "length"] = "accent",
) -> FocusResult:
    if mode not in MODES:
        raise ValueError(f"Unknown focus mode {mode!r}")
    if target is None:
        return FocusResult(audio, words, "neutral")
    if audio.ndim != 1 or audio.dtype != np.float32 or not np.isfinite(audio).all():
        raise ValueError("Expected a finite mono float32 waveform at 24 kHz")
    if not words:
        return FocusResult(audio, words, "unaligned")
    if type(target.index) is not int or not 0 <= target.index < len(words):
        return FocusResult(audio, words, "wrong_target")
    word = words[target.index]
    if word.text.casefold() != target.text.replace("’", "'").casefold():
        return FocusResult(audio, words, "wrong_target")
    end = 0
    for item in words:
        if not end <= item.start <= item.vowel_start <= item.vowel_end <= item.end <= len(audio):
            raise ValueError("Invalid or overlapping word boundaries")
        end = item.end
    original = audio[word.start:word.end]
    if len(original) < RATE * 70 // 1000 or np.max(np.abs(original)) < 0.01:
        return FocusResult(audio, words, "insufficient_audio")
    changed, cycles, added = original, 0, 0
    updated = word
    if mode != "level" and word.vowel_end > word.vowel_start:
        marks = _pulses(audio, word)
        if marks is not None:
            local = marks - word.start
            edited = _overlap_add(original, local, round(len(original) * STRETCH), RISE_ST if mode == "accent" else 0)
            if edited is not None:
                changed = np.concatenate((original[:local[0]], edited, original[local[-1]:]))
                cycles = len(marks) - 1
                added = len(changed) - len(original)
                boundaries = np.array([word.vowel_start, word.vowel_end])
                delta = np.interp(boundaries, [marks[0], marks[-1]], [0, added])
                left, right = np.rint(boundaries + delta).astype(int).tolist()
                updated = replace(word, end=word.end + added, vowel_start=left, vowel_end=right)
    if not added and mode == "length":
        return FocusResult(audio, words, "no_periodic_region")
    level = _with_level(audio, word, changed, 0.0 if mode == "length" else GAIN_DB)
    if level is None:
        return FocusResult(audio, words, "headroom")
    adjusted, gain_db = level
    if not added and gain_db < 0.1:
        return FocusResult(audio, words, "headroom")
    output = np.concatenate((audio[:word.start], adjusted, audio[word.end:]))
    spans = words[:target.index] + (updated,) + tuple(w.shifted(added) for w in words[target.index + 1:])
    status = "level_fallback" if mode == "accent" and not added else mode
    return FocusResult(output, spans, status, added, float(gain_db), cycles)
