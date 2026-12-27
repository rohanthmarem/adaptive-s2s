from __future__ import annotations

from zipfile import ZipFile

import numpy as np

from scripts.reasoning_contrast_score import read_clock
from scripts.reasoning_contrast_source import (
    ARCHIVE,
    EXPERIMENT,
    FRAME,
    meetings,
    read_words,
    save,
    stream_name,
)


def activity(spans, n):
    active = np.zeros(n + 1, dtype=np.int16)
    for a, b in spans:
        i = max(0, (a + FRAME - 1) // FRAME)
        j = min(n, (b + FRAME - 1) // FRAME)
        if i < j:
            active[i] += 1
            active[j] -= 1
    return active[:-1].cumsum() > 0


def alignment(mask, signal):
    count = len(mask)
    grid = 1 << (2 * count - 1).bit_length()
    radius = min(750, count // 4)
    x = mask.astype(float) - mask.mean()
    y = signal.astype(float) - signal.mean()
    norm = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    if not norm:
        raise ValueError("Empty alignment contrast")
    cross = np.fft.irfft(np.fft.rfft(y, grid) * np.fft.rfft(x, grid).conj(), grid)
    lags = np.arange(-radius, radius + 1)
    best = int(lags[cross[lags].argmax()])
    return {
        "best_audio_lag_ms": 20 * best,
        "at_zero": round(float(cross[0]) / norm, 5),
        "best": round(float(cross[best]) / norm, 5),
    }


def audit():
    report = {}
    with ZipFile(ARCHIVE) as archive:
        for session in meetings():
            clock = read_clock(session)
            spans = []
            for role in session["speakers"]:
                spans.extend(read_words(archive, stream_name(session, role))[2])
            mask = activity(spans, len(clock))
            active = np.flatnonzero(mask)
            region = slice(active[0], active[-1] + 1)
            levels = np.asarray(clock[region, 32], dtype=float)
            speech = mask[region]
            thirds = [
                alignment(a, b)
                for a, b in zip(np.array_split(speech, 3), np.array_split(levels, 3))
            ]
            report[session["meeting"]] = {
                "relative_energy": alignment(speech, levels),
                "thirds": thirds,
                "voiced": alignment(speech, clock[region, 36]),
                "warning": any(
                    abs(v["best_audio_lag_ms"]) > 100 or v["at_zero"] < 0.15
                    for v in thirds
                ),
                "annotated_seconds_after_end": round(
                    max(0, max(b for _, b in spans) - len(clock) * FRAME) / 1e6, 3
                ),
                "seconds_after_last_annotation": round(
                    (len(clock) - region.stop) * 0.02, 3
                ),
            }
    save(EXPERIMENT / "contrast_clock.json", report)
    print(
        {
            k: (
                v["relative_energy"]["best_audio_lag_ms"],
                v["relative_energy"]["at_zero"],
                v["warning"],
            )
            for k, v in report.items()
        }
    )
