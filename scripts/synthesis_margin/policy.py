from __future__ import annotations

from dataclasses import dataclass

RATE = 24000
FRAME = 300
LOOKAROUND = 20
KEEP_HEAD = 18
HEAD_LIMIT = 22
TAIL_LIMIT = 16
MIN_RETAINED = 48
END_MARKS = ".,!?:;"
FADE = 120
EDGE_PEAK = 0.010
EDGE_RMS = 0.0025


@dataclass(frozen=True, slots=True)
class Cut:
    head: int = 0
    tail: int = 0

    def span(self, frames):
        return self.head, frames - self.tail

    def omitted(self):
        return self.head + self.tail

    def support(self):
        return tuple(x * FRAME + (FADE if x else 0) for x in (self.head, self.tail))


def predict(durations, terminal):
    if len(durations) < 4 or min(durations) < 1:
        return Cut()
    head = min(HEAD_LIMIT, max(0, 2 * int(durations[0]) - KEEP_HEAD))
    tail = min(TAIL_LIMIT, 2 * int(durations[-2])) if terminal else 0
    space = max(0, int(sum(durations)) * 2 - MIN_RETAINED)
    if head + tail > space:
        return Cut(head * space // (head + tail), tail * space // (head + tail))
    return Cut(head, tail)


def overlap(cut, reference_head, reference_tail):
    left, right = cut.support()
    return max(0, left - reference_head), max(0, right - reference_tail)


def risk(pcm, cut):
    import numpy as np

    if not np.isfinite(pcm).all():
        return "nonfinite"
    if np.max(np.abs(pcm)) > 1:
        return "overrange"
    for side, count, edge in (("leading", cut.head, pcm[:FRAME]), ("trailing", cut.tail, pcm[-FRAME:])):
        if count and (np.max(np.abs(edge)) > EDGE_PEAK or np.mean(edge * edge) > EDGE_RMS**2):
            return side
    return None


def restore(pcm, cut, fade):
    import numpy as np

    head = cut.head * FRAME
    result = np.zeros(len(pcm) + cut.omitted() * FRAME, dtype=pcm.dtype)
    body = result[head:head + len(pcm)]
    body[:] = pcm
    if cut.head:
        body[:FADE] *= fade
    if cut.tail:
        body[-FADE:] *= fade[::-1]
    return result
