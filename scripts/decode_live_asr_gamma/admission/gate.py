from __future__ import annotations

from dataclasses import dataclass


FRAME = 512
CHUNK = 1280
QUIET_TARGET = 19
GRACE_NS = 64_000_000
MIN_VOICED = 4


@dataclass(frozen=True)
class Observation:
    sample: int
    voiced: int
    quiet: int
    closed: bool
    begin_ns: int
    visible_ns: int


@dataclass(frozen=True)
class Decision:
    action: str
    at_ns: int
    sample: int

    def merges(self, cut):
        return self.action in ("coalesce", "closed") and frontend_chunks(self.sample) > frontend_chunks(cut)


def frontend_chunks(samples):
    return samples // FRAME * FRAME // CHUNK


def classify(observations, cut, start_ns):
    i = 0
    while i < len(observations) and observations[i].visible_ns <= start_ns:
        i += 1
    if not i or observations[i - 1].sample < cut:
        raise ValueError("Unpublished input")
    if i < len(observations) and observations[i].begin_ns <= start_ns:
        return Decision("publication_race", start_ns, cut)
    current = observations[i - 1]
    if current.closed:
        return Decision("closed", start_ns, current.sample)
    if current.voiced < MIN_VOICED or not QUIET_TARGET - 2 <= current.quiet < QUIET_TARGET:
        return Decision("immediate", start_ns, cut)
    deadline = start_ns + GRACE_NS
    for observed in observations[i:]:
        if observed.visible_ns > deadline:
            break
        if observed.voiced != current.voiced or observed.quiet != current.quiet + 1:
            return Decision("resume", observed.visible_ns, observed.sample)
        if observed.closed:
            return Decision("coalesce", observed.visible_ns, observed.sample)
        if observed.quiet >= QUIET_TARGET:
            return Decision("missed_close", observed.visible_ns, observed.sample)
        current = observed
    return Decision("expired", deadline, cut)
