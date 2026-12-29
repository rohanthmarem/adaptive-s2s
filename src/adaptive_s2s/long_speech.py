from __future__ import annotations

import numpy as np

SAMPLES = 1280
MAX_TICKS = 1125
CHANNELS = 512
GROUP = 10
SIZE = 280


def validate(values, expected):
    if set(values) != {"frames", "samples"} or not 0 < len(expected) <= GROUP:
        raise ValueError("Unexpected speech pack keys or size")
    frames = values["frames"]
    lengths = values["samples"]
    if (
        lengths.dtype != np.int64
        or lengths.shape != (len(expected),)
        or not np.array_equal(lengths, expected)
        or np.any(lengths < 1)
        or np.any(lengths > MAX_TICKS * SAMPLES)
    ):
        raise ValueError("Inconsistent source lengths or order")
    boundaries = ((lengths + SAMPLES - 1) // SAMPLES) * 4
    if (
        frames.dtype != np.float16
        or frames.shape != (int(boundaries.sum()), CHANNELS)
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Changed or incomplete stem frames")
    return np.split(frames, np.cumsum(boundaries)[:-1])
