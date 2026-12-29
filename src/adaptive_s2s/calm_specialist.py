import numpy as np

MODES = ("anchor", "family", "balanced", "constant", "reverse")
NEUTRAL = 4
CALM = 6


def combine(generalist: np.ndarray, specialist: np.ndarray, mode: str = "anchor") -> np.ndarray:
    if (
        mode not in MODES
        or generalist.shape != specialist.shape
        or not generalist.size
        or not generalist.ndim
        or generalist.shape[-1] != 8
        or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (generalist, specialist))
    ):
        raise ValueError("Expected matching finite eight-class calibrated scores and a fixed rule")
    base = generalist[..., NEUTRAL].astype(np.float64)
    calm = generalist[..., CALM].astype(np.float64)
    odds = specialist[..., CALM].astype(np.float64) - specialist[..., NEUTRAL]
    if mode == "balanced":
        odds = 0.5 * (odds + (calm - base))
    elif mode == "constant":
        odds = np.zeros_like(base)
    elif mode == "reverse":
        odds = -odds
    out = generalist.copy()
    if mode == "family":
        mass = np.logaddexp(base, calm)
        out[..., NEUTRAL] = mass - np.logaddexp(0, odds)
        out[..., CALM] = mass - np.logaddexp(0, -odds)
    else:
        out[..., CALM] = base + odds
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite specialist logits")
    return out
