from dataclasses import dataclass

from reasoning_gap_data import ACTIONS, CLOCK, PLAN, TICK, require

RULE = PLAN["trigger"]
FIRST = RULE["first_quiet_frames"]
MINIMUM = RULE["min_voiced_frames"]


@dataclass(frozen=True, slots=True)
class Candidate:
    start: int
    stop: int
    count: int
    preceding: int

    @property
    def tick(self):
        return self.stop * CLOCK // TICK

    @property
    def frame(self):
        return self.stop + FIRST


class Detector:
    def __init__(self):
        self.time = self.start = self.stop = self.count = self.preceding = 0

    def step(self, probability):
        require(0 <= probability <= 1, "Non-probability in VAD track")
        threshold = (
            RULE["sustain_only_after_voiced"]
            if self.stop and self.stop == self.time
            else RULE["threshold"]
        )
        self.time += 1
        if probability >= threshold:
            if not self.count:
                self.start = self.time - 1
                self.preceding = self.start - self.stop
            self.count += 1
            self.stop = self.time
            return True, None
        if self.count and self.time - self.stop == FIRST:
            value = Candidate(self.start, self.stop, self.count, self.preceding)
            self.count = 0
            if value.count >= MINIMUM:
                return False, value
        return False, None


def stream(probabilities, decide):
    detector = Detector()
    deadline = None
    for p in probabilities:
        active, candidate = detector.step(p)
        if active:
            deadline = None
        if candidate is not None:
            delay = decide(candidate)
            require(delay in ACTIONS, "Wait outside locked grid")
            deadline = candidate.stop + delay
        if deadline == detector.time:
            yield deadline
            deadline = None


def track(probabilities):
    detector = Detector()
    active, events, limits = bytearray(), [], []
    for p in probabilities:
        on, candidate = detector.step(p)
        active.append(on)
        if on and len(events) > len(limits):
            limits.append(detector.time - 1 - events[-1].stop)
        if candidate is not None:
            events.append(candidate)
    if len(events) > len(limits):
        limits.append(detector.time - events[-1].stop)
    require(
        len(events) == len(limits) and all(t >= FIRST for t in limits),
        "Invalid deadlines",
    )
    return tuple(events), tuple(limits), active
