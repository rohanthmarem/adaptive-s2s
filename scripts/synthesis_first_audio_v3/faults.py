from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from inkling_duplex.live import DUCK_GAIN

from .clocks import play
from .protocol import BLOCK, CASES, RATE, TICK_MS
from .publication import Delivery, Owner, gap, parts

TEXT = CASES[0][3]
FIRST, SECOND = parts(TEXT)
WORD = RATE // 5


def markers(text, sign):
    return np.repeat(np.arange(1, len(text.split()) + 1, dtype=np.float32) * sign / 64, WORD)


class Synthetic:
    voice = "af_heart"
    speed = 1.0

    def __init__(self, fault=None):
        self.fault = fault
        self.events = []
        self.cancellations = 0
        self.during_second = None

    def cancel(self):
        self.cancellations += 1

    def synthesize(self, text, style):
        self.events.append((text, style.speed))
        if text == TEXT:
            return np.concatenate((markers(FIRST, 1), gap(self), markers(SECOND, -1)))
        if text == FIRST:
            if self.fault == "silent_first":
                return np.zeros(len(FIRST.split()) * WORD, np.float32)
            return markers(text, 1)
        if text != SECOND:
            raise ValueError("Unexpected synthetic sentence")
        if self.during_second:
            self.during_second()
        if self.fault == "empty_second":
            return np.empty(0, np.float32)
        if self.fault == "nonfinite":
            return np.array([np.nan], np.float32)
        if self.fault == "suffix_exception":
            raise RuntimeError("Injected failure")
        if self.fault == "wrong_rate":
            raise RuntimeError("Unexpected sample rate")
        return markers(text, -1)


def setup(pool, arm="B", revision=0, voice=None, authorized=True, route="confirmed_direct"):
    voice = voice or Synthetic()
    owner = Owner((1, revision, TEXT))
    delivery = Delivery(voice, pool, arm, TEXT, SimpleNamespace(speed=1.15), False, owner, route)
    if authorized:
        owner.authorize(delivery.key)
    return delivery


def marker_cuts(pool, arm):
    first = len(FIRST.split()) * WORD
    second = first + len(gap(Synthetic()))
    cuts = {"first_phone": 1, "inside_first": WORD - 1, "last_first_word": first,
            "pause": (first + second) // 2, "second_phone": second + 1,
            "inside_second": second + WORD - 1, "end": second + len(SECOND.split()) * WORD}
    cuts.update({f"edge_{n}_{d}": n + d for n in (first, second) for d in (-1, 0, 1)})
    rows = {}
    for name, position in cuts.items():
        stream = setup(pool, arm)
        stream.run()
        owner = stream.owner
        output = owner.pull(stream.key, position)
        spoken = stream.cancel().split()
        finished = min(first, position) // WORD + max(0, position - second) // WORD
        if spoken != TEXT.split()[:len(spoken)]:
            raise RuntimeError("Reordered interruption history")
        rows[name] = dict(position=position, credited=len(spoken), complete=finished,
                          overcredit=max(0, len(spoken) - finished), undercredit=max(0, finished - len(spoken)),
                          stale_samples=int(np.count_nonzero(owner.pull(stream.key, BLOCK))),
                          same_samples=output.tobytes() == Synthetic().synthesize(TEXT, stream.style)[:position].tobytes())
    return rows


def disruptions(pool):
    rows = {}
    for name in ("empty_second", "suffix_exception", "nonfinite", "wrong_rate"):
        stream = setup(pool, voice=Synthetic(name))
        owner = stream.owner
        already_heard = []
        stream.voice.during_second = lambda: already_heard.append(owner.pull(stream.key, BLOCK))
        try:
            stream.run()
        except (ValueError, RuntimeError) as exc:
            rows[name] = dict(
                detected=owner.failed, exception=type(exc).__name__,
                irreversible_samples=sum(int(np.count_nonzero(x)) for x in already_heard),
                prefix_published=bool(owner.sent), retained_packets=len(owner.player.queue),
                replayed=len(stream.voice.events) > 2,
                stale_samples=int(np.count_nonzero(owner.pull(stream.key, BLOCK))),
            )
        else:
            rows[name] = dict(detected=False)
    return rows


def late():
    first = len(FIRST.split()) * WORD
    pause = len(gap(Synthetic()))
    deadline = (first + pause) // BLOCK * TICK_MS
    data = dict(early=True, audio=dict(samples=first + pause + WORD, prefix_samples=first,
                                      pause_samples=pause, onset_sample=0))
    return {tag: play(data | dict(timing=dict(publish_ms=0, complete_ms=deadline + delta)), 0, "wake32", 0)
            for tag, delta in (("before", -1), ("exact", 0), ("after", 1), ("delayed", 120))}


def run():
    with ThreadPoolExecutor(max_workers=1) as pool:
        cuts = {arm: marker_cuts(pool, arm) for arm in ("A", "B")}
        failures = disruptions(pool)
        duck = setup(pool)
        duck.run()
        duck.owner.player.duck()
        attenuated = duck.owner.pull(duck.key, BLOCK)
        gain = np.array_equal(attenuated, markers(FIRST, 1)[:BLOCK] * DUCK_GAIN)
    return dict(cuts=cuts, suffix=failures, late=late(), duck=bool(gain))
