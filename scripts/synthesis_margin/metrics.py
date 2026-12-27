from __future__ import annotations

import math
import re
from statistics import median

from .plan import ASR_LIMITS, WAVE_LIMITS
from .policy import FRAME, RATE, Cut, overlap

NUMBERS = {str(i): word for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
)}


def words(text):
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)*|[0-9]+", text.lower().replace("’", "'"))
    return [NUMBERS.get(s, s.replace("'", "")) for s in tokens]


def word_score(turn, transcript):
    target, boundary = [], set()
    for phrase in turn.phrases:
        for sentence in re.split(r"(?<=[.!?])\s+", phrase):
            pieces = words(sentence)
            if not pieces:
                raise ValueError("Empty speech target")
            boundary.update((len(target), len(target) + len(pieces) - 1))
            target.extend(pieces)
    heard = words(transcript)
    costs = [list(range(len(heard) + 1))]
    for row, word in enumerate(target, 1):
        current = [row]
        for col, other in enumerate(heard, 1):
            current.append(min(current[-1] + 1, costs[-1][col] + 1, costs[-1][col - 1] + (word != other)))
        costs.append(current)
    i, j = len(target), len(heard)
    hits = set()
    while i and j:
        if target[i - 1] == heard[j - 1]:
            hits.add(i - 1)
            i -= 1
            j -= 1
        elif costs[i][j] == costs[i - 1][j - 1] + 1:
            i -= 1
            j -= 1
        elif costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return dict(words=len(target), errors=costs[-1][-1], edge_words=len(boundary), edge_misses=len(boundary - hits))


def frames(signal, length):
    import numpy as np

    padded = np.pad(signal.astype("d"), length // 2)
    return np.lib.stride_tricks.sliding_window_view(padded, length)[::RATE // 100]


def levels(signal):
    import numpy as np

    return 10 * np.log10(np.maximum(1e-12, np.mean(frames(signal, RATE // 50)**2, axis=1)))


def spectrum(signal):
    import numpy as np

    return tuple(np.abs(np.fft.rfft(frames(signal, n) * np.hanning(n), axis=-1))
                 for n in (RATE // 50, RATE // 25))


def pitch(signal):
    import numpy as np

    rows = frames(signal, RATE // 25)
    step = rows.shape[-1]
    rows = rows - rows.mean(axis=1, keepdims=True)
    corr = np.fft.irfft(np.abs(np.fft.rfft(rows, n=2 * step, axis=1))**2, axis=1)
    lags = np.arange(RATE // 450 - 1, RATE // 50 + 2)
    power = np.pad(np.cumsum(rows**2, axis=1), ((0, 0), (1, 0)))
    norm = power[:, step - lags] + power[:, -1:] - power[:, lags]
    score = 2 * corr[:, lags] / np.maximum(1e-12, norm)
    center = score[:, 1:-1]
    peaks = (center > 0.60) & (center >= score[:, :-2]) & (center > score[:, 2:])
    output = np.where(peaks, center - 0.04 * np.log2(lags[1:-1] / 53), -np.inf)
    chosen = output.argmax(axis=1) + 1
    a, b, c = (score[np.arange(len(chosen)), chosen + k] for k in (-1, 0, 1))
    fraction = np.clip((c - a) / np.maximum(1e-9, 2 * (2 * b - a - c)), -0.5, 0.5)
    return np.where(peaks.any(axis=1), RATE / (lags[chosen] + fraction), 0.0)


def quiet_ms(pcm):
    import numpy as np

    active = np.flatnonzero(levels(pcm) >= -45)
    if not active.size:
        raise ValueError("No active returned speech")
    return int(max(np.diff(active), default=1) - 1) * 10


def drift(reference, actual, event):
    import numpy as np
    from kokoro_onnx.trim import trim

    if reference.shape != actual.shape or reference.size != event["frames"] * FRAME:
        raise ValueError("Raw audio no longer shares a sample clock")
    cut = Cut(event["head"], event["tail"])
    _, (head, end) = trim(reference)
    _, (new_head, new_end) = trim(actual)
    lead, trail = map(int, overlap(cut, head, len(reference) - end))
    lost = lead + trail
    left, right = cut.support()
    omitted_peak = max(float(np.abs(reference[:left]).max(initial=0)),
                       float(np.abs(reference[len(reference) - right:]).max(initial=0)))
    accepted = cut.omitted() > 0 and not event["fallback"]
    ref = levels(reference)
    current = levels(actual)
    active = ref >= -45
    new_active = current >= -45
    if not active.any() or not new_active.any():
        raise ValueError("Silent rendered phrase")
    duration = abs((new_end - new_head) - (end - head)) * 1000 / RATE
    a = np.flatnonzero(active)
    b = np.flatnonzero(new_active)
    edge = max(abs(a[0] - b[0]), abs(a[-1] - b[-1])) * 10
    f0, f1 = pitch(reference), pitch(actual)
    voiced = active & new_active & (f0 > 0) & (f1 > 0)
    pitch_delta = np.abs(1200 * np.log2(f0[voiced] / f1[voiced]))
    distance = [float(np.sqrt(np.sum((a - b)**2) / np.sum(a**2)))
                for a, b in zip(spectrum(reference), spectrum(actual), strict=True)]
    noise = float(np.sum((reference.astype("d") - actual)**2))
    power = float(np.sum(reference.astype("d")**2))
    return dict(
        raw_frames=event["frames"], proposed_frames=cut.omitted(),
        reference_head=int(head), reference_tail=int(len(reference) - end),
        head_support=left, tail_support=right, lead_overlap=lead, trail_overlap=trail,
        skipped_frames=cut.omitted() if accepted else 0,
        rerendered_frames=event["frames"] - cut.omitted() if event["fallback"] else 0,
        proposal_overlap=lost, lost=lost if accepted else 0, removed_peak=omitted_peak if accepted else 0,
        proposed_peak=omitted_peak, fallback=event["fallback"], spectral_distance=sum(distance) / 2,
        median_level_error_db=float(np.median(np.abs(ref[active] - current[active]))),
        median_pitch_error_cents=float(np.median(pitch_delta)) if voiced.any() else None,
        common_pitch_frames=int(voiced.sum()), active_mismatch=float(np.sum(active ^ new_active) / np.sum(active | new_active)),
        boundary_shift_ms=int(edge), trimmed_length_change_ms=float(duration),
        snr_db=10 * math.log10(power / noise) if noise else None,
        peak=float(np.max(np.abs(actual))), reference_peak=float(np.max(np.abs(reference))),
        added_overrange=int(np.max(np.abs(actual)) > 1 and np.max(np.abs(reference)) <= 1),
    )


def p95(items):
    values = sorted(items)
    return values[math.ceil(len(values) * 0.95) - 1]


def summary(rows):
    def values(key):
        return [x[key] for x in rows if x[key] is not None]

    def side(key, excess):
        proposed = [x for x in rows if x[key + "_support"]]
        applied = [x for x in proposed if not x["fallback"]]
        return dict(
            proposed=len(proposed), accepted=len(applied), reference_trimmed_samples=sum(values("reference_" + key)),
            proposed_samples=sum(x[key + "_support"] for x in proposed),
            accepted_samples=sum(x[key + "_support"] for x in applied),
            proposed_overlap_samples=sum(x[excess] for x in proposed), accepted_overlap_samples=sum(x[excess] for x in applied),
            minimum_clearance_samples=min((x["reference_" + key] - x[key + "_support"] for x in applied), default=None),
        )

    pitch_values = values("median_pitch_error_cents")
    return dict(
        leading=side("head", "lead_overlap"), trailing=side("tail", "trail_overlap"),
        cases=len(rows), p95_boundary_shift_ms=p95(values("boundary_shift_ms")),
        max_boundary_shift_ms=max(values("boundary_shift_ms")),
        p95_trimmed_length_change_ms=p95(values("trimmed_length_change_ms")),
        median_spectral_distance=median(values("spectral_distance")),
        p95_spectral_distance=p95(values("spectral_distance")),
        p95_median_level_error_db=p95(values("median_level_error_db")),
        p95_active_mismatch=p95(values("active_mismatch")),
        p95_median_pitch_error_cents=p95(pitch_values) if pitch_values else None,
        calls_with_pitch=len(pitch_values), common_pitch_frames=sum(values("common_pitch_frames")),
        lost_reference_samples=sum(values("lost")), proposal_reference_samples=sum(values("proposal_overlap")),
        proposal_breaches=sum(value > 0 for value in values("proposal_overlap")),
        largest_proposal_peak=max(values("proposed_peak")), largest_omitted_peak=max(values("removed_peak")),
        added_overrange_clips=sum(values("added_overrange")), max_peak=max(values("peak")),
        max_reference_peak=max(values("reference_peak")),
        nonfinite_fallbacks=sum(x["fallback"] == "nonfinite" for x in rows),
        raw_frames=sum(values("raw_frames")), proposed_frames=sum(values("proposed_frames")),
        omitted_frames=sum(values("skipped_frames")), wasted_retry_frames=sum(values("rerendered_frames")),
        net_avoided_fraction=(sum(values("skipped_frames")) - sum(values("rerendered_frames"))) / sum(values("raw_frames")),
        minimum_finite_snr_db=min(values("snr_db"), default=None),
        exact_calls=sum(x["snr_db"] is None for x in rows),
    )


def passes(split, wave, transcription):
    failures = [key for key, maximum in WAVE_LIMITS.items() if wave[key] is None or wave[key] > maximum]
    failures.extend(key for key, maximum in ASR_LIMITS[split].items() if transcription[key] > maximum)
    return failures
