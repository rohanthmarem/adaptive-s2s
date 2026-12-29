from __future__ import annotations

from torch import nn

from .causal_frontend import CausalSpeechStem
from .chunk_acoustics import WaveContext
from .gated_wave import GatedContext
from .speaker_stream import TAPS, SpeakerReadout, SpeakerStream

DEFAULT_LAYERS = (4, 8, 16)


def ordered(layers):
    keys = tuple(layers)
    if (
        len(keys) != len(TAPS)
        or any(type(i) is not int or i <= 0 for i in keys)
        or keys != tuple(sorted(set(keys)))
    ):
        raise ValueError("Select three increasing speech layer indices")
    return keys


class SelectedContext(nn.Module):
    def __init__(self, trunk: GatedContext, layers):
        super().__init__()
        if not isinstance(trunk, GatedContext) or not trunk.causal or trunk.shape.stem != 512:
            raise ValueError("Expected a causal 512-channel WavLM encoder")
        self.trunk = trunk
        self.shape = trunk.shape
        self.layers = ordered(layers)
        self.indices = tuple(self.shape.taps.index(i) for i in self.layers)

    def select(self, states):
        return tuple(states[i] for i in self.indices)

    def forward(self, frames, lengths=None):
        return self.select(self.trunk(frames.half().float(), lengths))

    def step(self, frames, state=None):
        states, cache = self.trunk.step(frames.half().float(), state)
        return self.select(states), cache


class GatedSpeech(WaveContext):
    def __init__(self, stem: CausalSpeechStem, context: GatedContext, layers=DEFAULT_LAYERS):
        nn.Module.__init__(self)
        if not isinstance(stem, CausalSpeechStem):
            raise TypeError("Expected the streaming WavLM waveform stem")
        self.context = SelectedContext(context, layers)
        self.stem = stem
        self.stem.projection = nn.Identity()
        self.requires_grad_(False).eval()

    @property
    def layers(self):
        return self.context.layers


class GatedReadout(SpeakerReadout):
    def __init__(self, names, bases, power, heads, layers):
        self.layers = ordered(layers)
        self.keys = tuple(names)
        branches = tuple(f"wf{i}" for i in self.layers)
        if (
            self.keys[:2] not in (("small", "wide_delta"), ("small", "small"))
            or self.keys[2:] != branches
            or set(self.keys) != set(bases)
        ):
            raise ValueError("Unexpected selection of listener views")
        aliases = dict(zip(branches, TAPS, strict=True))
        super().__init__(
            tuple(aliases.get(k, k) for k in self.keys),
            {aliases.get(k, k): v for k, v in bases.items()},
            power,
            heads,
        )


def reader(names, bases, power, heads, layers=DEFAULT_LAYERS):
    return GatedReadout(names, bases, power, heads, layers)


def stream(anchor, audio, readout):
    if (
        not isinstance(audio, GatedSpeech)
        or not isinstance(readout, GatedReadout)
        or audio.layers != readout.layers
    ):
        raise ValueError("The listener must match the loaded WavLM layers")
    return SpeakerStream(anchor, audio, readout)
