from __future__ import annotations

from .crosswave import Geometry, Speech
from .speaker_stream import TAPS, SpeakerReadout, SpeakerStream


class CrosswaveReadout(SpeakerReadout):
    def __init__(self, bases, power, heads, layers=Geometry().primary):
        self.layers = tuple(layers)
        if (
            len(self.layers) != len(TAPS)
            or any(type(k) is not int or k < 1 for k in self.layers)
            or self.layers != tuple(sorted(set(self.layers)))
        ):
            raise ValueError("Expected three increasing XLS-R layer numbers")
        self.keys = ("small", "wide_delta", *(f"x{k}" for k in self.layers))
        names = (*self.keys[:2], *TAPS)
        if set(bases) != set(self.keys):
            raise ValueError("Missing or unexpected Crosswave projection")
        mapped = {alias: bases[key] for alias, key in zip(names, self.keys, strict=True)}
        super().__init__(names, mapped, power, heads)


def stream(anchor, speech, readout):
    if (
        not isinstance(speech, Speech)
        or not isinstance(readout, CrosswaveReadout)
        or speech.layers != speech.context.shape.primary
        or speech.layers != readout.layers
    ):
        raise ValueError("Crosswave requires matched primary speech layers and readout")
    return SpeakerStream(anchor, speech, readout)
