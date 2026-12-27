from dataclasses import dataclass, field
from math import inf, isfinite

from reasoning_gap_data import ACTIONS, CLOCK, HORIZON, require
from reasoning_gap_trigger import FIRST, MINIMUM, RULE, Detector

from inkling_duplex.turns import TurnSettings, TurnTaker

TICK = CLOCK / 1_000_000
WATCH = 95
EXTRA = HORIZON // CLOCK
SUSTAIN = RULE["sustain_only_after_voiced"]
POLICIES = {
    "gamma18_live": (18, "live"),
    "gamma18_fresh": (18, "fresh"),
    "gamma18_bounded": (18, "bounded"),
    "gamma18_soft": (18, "soft"),
    "gamma19_live": (19, "live"),
    "gamma19_fresh": (19, "fresh"),
}


def tick(seconds):
    require(isfinite(seconds), "Nonfinite audio clock")
    index = round(seconds / TICK)
    require(index >= 0 and abs(seconds - index * TICK) < 1e-8, "Partial packet")
    return index


@dataclass
class Rearm:
    policy: str
    qualified: int = 0
    ready: int = 0
    due: int | None = None
    last_activity: int = 0
    reviews: list = field(default_factory=list)
    recoveries: list = field(default_factory=list)

    def __post_init__(self):
        require(
            self.policy in ("live", "bounded", "fresh", "soft"), "Unknown timer policy"
        )
        require(CLOCK == 32000 and EXTRA * CLOCK == HORIZON, "Wrong packet clock")

    def settings(self):
        maximum = WATCH * TICK if self.policy == "live" else inf
        return TurnSettings(end_silence_s=FIRST * TICK, max_silence_s=maximum)

    def observe(self, index, probability):
        if probability >= SUSTAIN:
            self.last_activity = index

    def qualify(self, event, wait):
        require(event.count >= MINIMUM and event.stop > 0, "Unqualified voice")
        require(wait is None or wait in ACTIONS, "Invalid gamma delay")
        if event.stop <= self.qualified:
            return False
        self.qualified = event.stop
        self.ready = event.frame
        self.due = event.stop + wait if wait is not None else None
        return True

    def deadline(self, voice_end, now):
        stop, current = tick(voice_end), tick(now)
        require(current >= stop + FIRST, "Premature deadline callback")
        if self.qualified == stop and current >= self.ready:
            if self.due is not None:
                return self.due * TICK if current <= self.due else None
            if current == stop + WATCH:
                if not self.recoveries or self.recoveries[-1][0] != stop:
                    self.recoveries.append([stop, current])
                return now
            return None
        if current == stop + WATCH and (
            not self.reviews or self.reviews[-1][0] != stop
        ):
            self.reviews.append([stop, current])
        if self.policy == "bounded" and current == stop + WATCH + EXTRA:
            return now
        if self.policy == "soft":
            require(self.last_activity <= current, "Future VAD activity")
            recent = max(stop, self.last_activity)
            if current == min(recent + WATCH, stop + WATCH + EXTRA):
                return now
        return None


def forbidden(*_):
    raise ValueError("No secondary speech or model calls in the controller")


def simulate(probabilities, schedules, policies=POLICIES):
    detector = Detector()
    clients = []
    result = {}
    for name, (arm, mode) in policies.items():
        guard = Rearm(mode)
        taker = TurnTaker(
            guard.settings(), forbidden, forbidden, deadline=guard.deadline
        )
        releases = []
        result[name] = {
            "endpoints": releases,
            "unqualified_timeouts": guard.reviews,
            "qualified_recoveries": guard.recoveries,
        }
        clients.append((arm, guard, taker, releases))
    soft = [g for _, g, _, _ in clients if g.policy == "soft"]
    used = []
    for i, probability in enumerate(probabilities, 1):
        _, event = detector.step(probability)
        for guard in soft:
            guard.observe(i, probability)
        if event is not None:
            require(event.frame == i, "Invalid eligibility clock")
            used.append(event.stop)
            for arm, guard, _, _ in clients:
                require(
                    guard.qualify(event, schedules[arm][event.stop]), "Stale decision"
                )
        seconds = i * CLOCK / 1_000_000
        for _, _, taker, releases in clients:
            for output in taker.step(seconds, probability, TICK, False):
                require(output.kind in ("candidate", "endpoint"), "Unexpected event")
                if output.kind == "endpoint":
                    releases.append([tick(taker.last_voice), i])
    for arm, _ in policies.values():
        require(used == list(schedules[arm]), "Gamma stops disagree with VAD")
    return result
