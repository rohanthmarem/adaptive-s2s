from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

TICK = 1280
WINDOW = 400
HOP = 160
HISTORY = WINDOW - HOP
MELS = 80
PER_TICK = TICK // HOP
MAX_TICKS = 375


@dataclass(frozen=True)
class MelState:
    past: np.ndarray
    peak: float
    ticks: int


def _pcm(x: np.ndarray) -> bool:
    return (
        isinstance(x, np.ndarray)
        and x.dtype == np.float32
        and x.ndim == 1
        and x.size > 0
        and np.max(np.abs(x)) <= 1.1
    )


class StreamMel:
    def __init__(self, filters: np.ndarray):
        if (
            not isinstance(filters, np.ndarray)
            or filters.shape != (MELS, WINDOW // 2 + 1)
            or filters.dtype != np.float32
            or not np.isfinite(filters).all()
            or (filters < 0).any()
            or (filters.max(1) <= 0).any()
        ):
            raise ValueError("Expected a finite nonnegative Whisper filter bank")
        self.matrix = np.ascontiguousarray(filters.T, dtype=np.float64)
        self.window = np.hanning(WINDOW + 1)[:-1]

    def __call__(
        self, pcm: np.ndarray, state: MelState | None = None
    ) -> tuple[np.ndarray, MelState]:
        if not _pcm(pcm) or len(pcm) % TICK:
            raise ValueError("Expected complete 80 ms mono float32 PCM ticks")
        count = len(pcm) // TICK
        if state is None:
            state = MelState(np.zeros(HISTORY, np.float32), -10.0, 0)
        if (
            not isinstance(state, MelState)
            or not _pcm(state.past)
            or len(state.past) != HISTORY
            or type(state.ticks) is not int
            or not 0 <= state.ticks <= MAX_TICKS - count
            or type(state.peak) is not float
            or not math.isfinite(state.peak)
            or state.peak < -10
        ):
            raise ValueError("Invalid history or end of position table")
        src = np.concatenate((state.past, pcm))
        frames = np.lib.stride_tricks.sliding_window_view(src, WINDOW)[::HOP]
        spectrum = np.fft.rfft(frames * self.window)
        power = spectrum.real**2 + spectrum.imag**2
        values = power @ self.matrix
        np.maximum(values, 1e-10, out=values)
        np.log10(values, out=values)
        block = values.reshape(count, PER_TICK, MELS)
        peaks = block.max(axis=(1, 2))
        peaks[0] = max(peaks[0], state.peak)
        np.maximum.accumulate(peaks, out=peaks)
        np.maximum(block, peaks[:, None, None] - 8, out=block)
        normalized = ((values + 4) * 0.25).astype(np.float32)
        return normalized, MelState(pcm[-HISTORY:].copy(), float(peaks[-1]), state.ticks + count)


def _ticks(a: np.ndarray):
    if (
        not isinstance(a, np.ndarray)
        or a.dtype != np.int64
        or a.ndim != 1
        or not len(a)
        or a.min() < 1
        or a.max() > MAX_TICKS
    ):
        raise ValueError("Expected complete positive tick counts")


def unpack(data: Mapping[str, np.ndarray], ticks: np.ndarray) -> list[np.ndarray]:
    _ticks(ticks)
    if set(data) != {"ticks", "mel"}:
        raise ValueError("Expected only features and tick counts")
    observed, mel = data["ticks"], data["mel"]
    _ticks(observed)
    if (
        not np.array_equal(ticks, observed)
        or not isinstance(mel, np.ndarray)
        or mel.dtype != np.float16
        or mel.shape != (int(ticks.sum()) * PER_TICK, MELS)
        or not np.isfinite(mel).all()
    ):
        raise ValueError("Invalid mel pack or recording order")
    return np.split(mel, ticks.cumsum()[:-1] * PER_TICK)


def pack(model: StreamMel, waves: Sequence[np.ndarray], ticks: np.ndarray) -> dict[str, np.ndarray]:
    _ticks(ticks)
    if len(waves) != len(ticks) or any(
        x.shape != (n * TICK,) for x, n in zip(waves, ticks, strict=True)
    ):
        raise ValueError("Expected matching trimmed recordings")
    frames = np.concatenate([model(x)[0] for x in waves])
    return {"ticks": ticks.copy(), "mel": frames.astype(np.float16)}
