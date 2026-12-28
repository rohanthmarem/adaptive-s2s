from __future__ import annotations

from time import perf_counter_ns

from .audit import RATE
from .gate import FRAME


def instrument(base):
    class ObservedRecord(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.observations = []

        def publish(self, stop, taker, t):
            began = perf_counter_ns()
            super().publish(stop, taker, t)
            self.observations.append([
                stop - self.first, round(taker.voiced * RATE / FRAME), self.quiet,
                not taker.turn_open, began,
            ])
            self.observations[-1].append(perf_counter_ns())

        def receipt(self, audio, trace):
            return super().receipt(audio, trace) | {"observations": self.observations}

    return ObservedRecord
