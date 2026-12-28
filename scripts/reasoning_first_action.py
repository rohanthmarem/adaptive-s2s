from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter_ns

from inkling_duplex.floor import ACKNOWLEDGE, LISTEN, RESPOND, FloorController
from inkling_duplex.turns import TurnSettings, TurnTaker
from scripts.reasoning_first_data import EVENTS, FRAME, HZ, QUIET

VOTES = (RESPOND, LISTEN, ACKNOWLEDGE)


class NativeFloor(FloorController):
    def __init__(self, predict, fallback=None):
        self.predict = predict
        self.fallback = fallback
        self.respond_threshold = 0.5

    def probabilities(self, history, heard, agent_active, agent_said="", silence=0.0, cue_summary=""):
        if agent_active:
            raise ValueError("Only silent assistant decisions are supported")
        scores = dict(zip(VOTES, map(float, self.predict(heard, silence)), strict=True))
        if not all(0 <= x <= 1 for x in scores.values()) or not math.isclose(sum(scores.values()), 1, abs_tol=1e-6):
            raise ValueError("Invalid action probabilities")
        return scores

    def __call__(self, heard, agent_active, silence):
        if agent_active and self.fallback is not None:
            return self.fallback(heard, agent_active, silence)
        return self.decide([], heard, agent_active, silence=silence)


@dataclass(frozen=True)
class FirstAction:
    vote: str | None
    emission: str | None
    reason: str
    check_s: float
    callback_ns: int


def replay(text, active_frames, floor, *, last_backchannel=-10.0):
    if active_frames < 1:
        raise ValueError("No active frames")
    votes = []

    def capture(heard, active, silence):
        decision = floor(heard, active, silence)
        votes.append(decision.action)
        return decision

    settings = TurnSettings(floor="model", backchannel=True)
    taker = TurnTaker(settings, lambda *_: text, None, floor=capture)
    taker.last_backchannel = last_backchannel
    frame_s = FRAME / HZ
    final = active_frames + QUIET
    for frame in range(1, final):
        if taker.step(frame * frame_s, float(frame <= active_frames), frame_s, False) or votes:
            raise RuntimeError("Premature native floor decision")
    check_s = final * frame_s
    start = perf_counter_ns()
    events = taker.step(check_s, 0.0, frame_s, False)
    elapsed = perf_counter_ns() - start
    if not votes and not events:
        if text and taker.turn_open:
            raise RuntimeError("Native floor clock changed")
        return FirstAction(None, None, "short" if not taker.turn_open else "empty", check_s, elapsed)
    if len(votes) != 1 or votes[0] not in VOTES or len(events) > 1:
        raise RuntimeError("Invalid native vote sequence")
    emission = events[0].kind if events else "hold"
    expected = EVENTS[VOTES.index(votes[0])]
    suppression = votes[0] == ACKNOWLEDGE and check_s - last_backchannel < settings.backchannel_every_s
    if emission != ("hold" if suppression else expected):
        raise RuntimeError("Unexpected native floor action")
    return FirstAction(votes[0], emission, "cooldown" if suppression else "native", check_s, elapsed)
