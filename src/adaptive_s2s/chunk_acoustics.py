from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .causal_frontend import CausalSpeechStem
from .chunk_teacher import CausalContext, ChunkState


@dataclass(frozen=True)
class WaveState:
    waveform: Tensor
    context: ChunkState


class WaveContext(nn.Module):
    samples = 1280

    def __init__(self, stem: CausalSpeechStem, context: CausalContext):
        super().__init__()
        if not isinstance(context, CausalContext) or context.shape.stem != 512:
            raise ValueError("A causal stack with 512 input channels is required")
        self.stem = stem
        self.stem.projection = nn.Identity()
        self.context = context
        self.requires_grad_(False).eval()

    def forward(self, pcm, ticks=None):
        if pcm.ndim != 2 or not pcm.shape[1] or pcm.shape[1] % self.samples:
            raise ValueError("Only nonempty complete 80 ms ticks are accepted")
        features, _ = self.stem.features(pcm)
        return self.context(features, None if ticks is None else ticks * 4)[-1]

    @torch.inference_mode()
    def step(self, pcm, state=None):
        if pcm.ndim != 2 or pcm.shape[1] != self.samples:
            raise ValueError("Expected 1,280 samples")
        if state is not None and state.waveform.shape != (pcm.shape[0], self.stem.context):
            raise ValueError("Incompatible speech stem state")
        features, tail = self.stem.features(pcm, None if state is None else state.waveform)
        outputs, memory = self.context.step(features, None if state is None else state.context)
        return outputs[-1], WaveState(tail, memory)
