import math
from dataclasses import dataclass
from numbers import Real

from .focus_cue import peak
from .word_focus import phrases


@dataclass(frozen=True)
class LocalPeak:
    index: int
    members: tuple[int, ...]
    gap: int


def positions(trace, threshold):
    if type(threshold) is not int or not 0 <= threshold <= 254:
        raise ValueError("Expected a calibrated word gap")
    end = trace["audio_ms"]
    delay = trace["delay_ms"]
    if (
        isinstance(end, bool)
        or not isinstance(end, Real)
        or not math.isfinite(end)
        or end < 0
        or type(delay) is not int
        or delay not in (0, 80, 160)
        or trace.get("focus", {}).get("available_ms") != end
    ):
        raise ValueError("Expected completed word scores")
    stop = 0.08 * (int(end // 80) - delay // 80)
    words = trace["words"]
    for indices, _, _ in phrases(words, stop):
        best = peak(words[i].get("focus_id", 0) for i in indices)
        if best and best[1] > threshold:
            yield LocalPeak(indices[best[0]], tuple(indices), best[1])


def collect(trace, threshold):
    result = []
    for item in positions(trace, threshold):
        row = trace["words"][item.index]
        result.append(
            {
                "word": item.index + 1,
                "text": row["text"],
                "start": row["start"],
                "end": row["end"],
                "gap": item.gap,
                "span": [item.members[0] + 1, item.members[-1] + 1],
                "available_ms": trace["audio_ms"],
            }
        )
    return result
