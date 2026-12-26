import re

import numpy as np

from .speech import OUTPUT_RATE
from .turns import is_backchannel

MAX_SKIP = OUTPUT_RATE * 40 // 1000
MARGIN = OUTPUT_RATE * 8 // 1000
SILENT_PEAK = 0.001
ACKNOWLEDGEMENT = re.compile(
    r"^(?:(?:i )?got it|sounds good|all right|i (?:see|understand|hear you)|understood|acknowledged|gotcha|"
    r"absolutely|of course|thanks|thank you|no problem|that makes sense|oh[, ]+(?:okay|no|nice)|"
    r"ok(?:ay)?|sure|alright|well|yeah|yep|yes|right|mm[- ]?hmm|uh[- ]?huh)(?=\s|[,;:.!?…—–]|$)",
    re.IGNORECASE,
)


def eligible_opening(phrase: str) -> bool:
    text = " ".join(phrase.split()).lstrip("\"'“‘")
    return bool(text) and not is_backchannel(text) and not ACKNOWLEDGEMENT.match(text)


def trim_leading_quiet(phrase: str, audio: np.ndarray) -> np.ndarray:
    if not eligible_opening(phrase):
        return audio
    if audio.ndim != 1 or audio.dtype.kind != "f" or len(audio) <= MARGIN:
        return audio
    lead = np.abs(audio[:MAX_SKIP + MARGIN])
    if not np.isfinite(lead).all():
        return audio
    active = np.flatnonzero(lead >= SILENT_PEAK)
    if not active.size:
        rest = audio[MAX_SKIP + MARGIN:]
        if not rest.size or not (rest.max() >= SILENT_PEAK or rest.min() <= -SILENT_PEAK):
            return audio
    limit = int(active[0]) - MARGIN if active.size else MAX_SKIP
    if limit <= 0:
        return audio
    left = max(0, limit - OUTPUT_RATE // 1000)
    cut = left + int(lead[left:limit + 1].argmin())
    return audio[cut:]
