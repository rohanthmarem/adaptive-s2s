from typing import NamedTuple

import numpy as np


AFFECT_LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "calm", "surprised")
TONE_LABELS = ("neutral", "happy", "sad", "angry")
_CODES = np.array(
    [TONE_LABELS.index(name) if name in TONE_LABELS else 0 for name in AFFECT_LABELS],
    dtype=np.int64,
)
_PROJECTION = np.eye(len(TONE_LABELS), dtype=np.float64)[_CODES]


class ToneRoute(NamedTuple):
    codes: np.ndarray
    weights: np.ndarray


def route_tone(logits: np.ndarray) -> ToneRoute:
    if not isinstance(logits, np.ndarray) or np.ma.isMaskedArray(logits):
        raise ValueError("Expected unmasked NumPy speech logits")
    rows = np.asarray(logits)
    if (
        rows.ndim != 2
        or not len(rows)
        or rows.shape[1] != len(AFFECT_LABELS)
        or rows.dtype.kind != "f"
        or rows.itemsize not in (2, 4, 8)
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Expected nonempty finite FP16, FP32 or FP64 speech logits [N, 8]")
    rows = np.asarray(rows, dtype=np.float64, order="C")
    codes = _CODES[rows.argmax(axis=1)]
    with np.errstate(over="ignore", under="ignore"):
        mass = np.exp(rows - rows.max(axis=1, keepdims=True))
        mass /= mass.sum(axis=1, keepdims=True)
        weights = (mass @ _PROJECTION).astype(np.float32)
    return ToneRoute(codes, weights)
