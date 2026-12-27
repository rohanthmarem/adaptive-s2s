from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import numpy as np
import parselmouth

from synthesis_focus_render import RATE

STEP = 0.010
MIN_FRAMES = 3
LIFT_ST = 0.75
ENERGY_DB = 0.5
FRAME = 600
ATTENUATION = 0.03
FILTERED = dict(
    time_step=STEP, pitch_floor=50, pitch_ceiling=800, max_number_of_candidates=15, very_accurate=False,
    silence_threshold=0.09, voicing_threshold=0.50, octave_cost=0.055, octave_jump_cost=0.35,
    voiced_unvoiced_cost=0.14,
)
RAW = dict(time_step=STEP, pitch_floor=65, pitch_ceiling=450)


@dataclass(frozen=True)
class Contour:
    seconds: np.ndarray
    hz: np.ndarray

    def voiced(self, begin, end):
        return (self.seconds >= begin) & (self.seconds < end) & (self.hz > 0)

    def q80(self, begin, end):
        values = self.hz[self.voiced(begin, end)]
        if len(values) >= MIN_FRAMES:
            return float(12 * np.log2(np.quantile(values, 0.8)))
        return None


def contour(audio, filtered):
    params = FILTERED if filtered else RAW
    if filtered:
        size = 1 << (len(audio) + RATE - 1).bit_length()
        frequencies = np.fft.rfftfreq(size, 1 / RATE)
        response = ATTENUATION ** np.square(frequencies / params["pitch_ceiling"])
        audio = np.fft.irfft(np.fft.rfft(audio, n=size) * response, n=size)[:len(audio)]
    pitch = parselmouth.Sound(audio, sampling_frequency=RATE).to_pitch_ac(**params)
    return Contour(pitch.xs(), pitch.selected_array["frequency"].copy())


@dataclass(frozen=True)
class Signal:
    samples: np.ndarray
    filtered: Contour
    raw: Contour

    @classmethod
    def measure(cls, samples):
        return cls(samples, contour(samples, True), contour(samples, False))


def paired_pitch(before, after):
    offset = int(np.floor((before.seconds[0] - after.seconds[0]) / STEP + 0.5 + 1e-9))
    index = np.arange(len(before.seconds)) + offset
    valid = (index >= 0) & (index < len(after.hz)) & (before.hz > 0)
    matched = np.clip(index, 0, len(after.hz) - 1)
    valid &= (after.hz[matched] > 0) & (np.abs(after.seconds[matched] - before.seconds) <= STEP / 2 + 1e-9)
    return before.seconds[valid], 12 * np.log2(after.hz[matched[valid]] / before.hz[valid])


def sustained(before, after):
    times, delta = paired_pitch(before, after)
    active = times[delta >= LIFT_ST]
    runs = np.split(active, np.flatnonzero(np.diff(active) > STEP * 1.5) + 1)
    longest = max(map(len, runs))
    matches = [run for run in runs if len(run) == longest]
    center = float(matches[0].mean()) if longest >= MIN_FRAMES and len(matches) == 1 else None
    return dict(run_frames=longest, run_center_s=center, run_tied=longest >= MIN_FRAMES and len(matches) > 1)


def intervals(record, spellings):
    words = record["words"]
    if words and [w["text"] for w in words] != spellings:
        raise ValueError("Clock and reference words differ")
    spans = []
    last = 0
    for w in words:
        start, end = w["start"], w["end"]
        if not last <= start <= w["vowel_start"] <= w["vowel_end"] <= end <= record["samples"] or start >= end:
            raise ValueError("Invalid source interval")
        spans.append((start, end))
        last = end
    return spans


def neutral_intervals(controls, spellings):
    neutral = controls["neutral"]
    a, b = (controls[f"sham_{side}"] for side in "ab")
    if any(r["pcm_sha256"] != neutral["pcm_sha256"] or r["samples"] != neutral["samples"] for r in (a, b)):
        raise ValueError("A zero-control waveform differs from the neutral baseline")
    if a["words"] != b["words"]:
        raise ValueError("The zero-control clocks disagree")
    return intervals(a, spellings)


def rms_change(before, after):
    a, b = (np.mean(np.square(x, dtype=np.float64)) for x in (before, after))
    return float(10 * np.log10(b / a)) if min(a, b) > 0 else None


def movement(before, after, spans, shift=0):
    times, delta = paired_pitch(before.filtered, after.filtered)
    words = []
    for left, right in spans:
        start, stop = max(0, left + shift), min(len(before.samples), len(after.samples), right + shift)
        t0, t1 = start / RATE, stop / RATE
        local = delta[(times >= t0) & (times < t1)]
        entry = dict(frames=len(local), pitch_st=float(np.median(local)) if len(local) >= MIN_FRAMES else None)
        if not shift:
            counts = [int(s.filtered.voiced(t0, t1).sum()) for s in (before, after)]
            entry.update(
                rms_db=rms_change(before.samples[start:stop], after.samples[start:stop]) if stop > start else None,
                voiced_ms=(counts[1] - counts[0]) * STEP * 1000,
            )
        words.append(entry)
    return words


def locate(values, threshold):
    ranked = sorted((value, i) for i, value in enumerate(values) if value is not None)
    if len(ranked) < 2:
        return None, "insufficient_words"
    if ranked[-1][0] < threshold:
        return None, "below_threshold"
    if ranked[-1][0] - ranked[-2][0] <= 1e-6:
        return None, "tie"
    return ranked[-1][1], "localized"


def classify(changes, target, foil):
    values = [w["pitch_st"] for w in changes]
    winner, status = locate(values, LIFT_ST)
    result = dict(winner=winner, eligible_words=sum(x is not None for x in values))
    if not values:
        status = "no_source_clock"
    elif values[target] is None:
        status = "no_target_voicing"
    elif values[foil] is None:
        status = "no_foil_voicing"
    elif winner is not None:
        status = "target" if winner == target else "foil" if winner == foil else "other"
    return result | dict(outcome=status)


def requested(changes, target, foil):
    result = classify(changes, target, foil)
    if not changes:
        return result
    energy = [w["rms_db"] for w in changes]
    strongest, _ = locate(energy, ENERGY_DB)
    rest = [value for i, value in enumerate(energy) if i != target and value is not None]
    peers = [w["pitch_st"] for i, w in enumerate(changes) if i != target and w["pitch_st"] is not None]
    target_db = energy[target]
    return result | dict(
        target_st=changes[target]["pitch_st"], foil_st=changes[foil]["pitch_st"],
        largest_other_st=max(peers, default=None), target_frames=changes[target]["frames"],
        other_abs_st=median(map(abs, peers)) if peers else None,
        target_db=target_db, relative_db=target_db - median(rest) if target_db is not None and rest else None,
        energy_winner=strongest, voiced_ms=changes[target]["voiced_ms"],
    )
