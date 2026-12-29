from __future__ import annotations

import torch
from torch import nn

from .affect_tokens import AFFECTS, native_span
from .qwen_audio_bridge import inject_soft_audio_embeddings
from .speech_centroids import check
from .speech_prompt import RADIUS, VARIANTS, SpeechPrompt


class AnchoredPrompt(nn.Module):
    def __init__(self, bridge: nn.Module, centroids: torch.Tensor, table: SpeechPrompt):
        super().__init__()
        check(centroids)
        if (
            table.variant not in VARIANTS
            or any(
                m.training or any(p.requires_grad for p in m.parameters()) for m in (bridge, table)
            )
            or not torch.isfinite(table.delta).all()
            or centroids.device != table.source.device
            or not torch.equal(bridge(centroids), table.source)
        ):
            raise ValueError("Require the original frozen projector, templates and fitted table")
        self.bridge = bridge
        self.table = table
        self.register_buffer("centroids", centroids.detach().clone())
        self.eval()

    def forward(self, codes: torch.Tensor, zero=False):
        if (
            self.training
            or codes.ndim != 1
            or not len(codes)
            or codes.dtype not in (torch.int32, torch.int64)
            or torch.any((codes < 0) | (codes >= len(AFFECTS)))
        ):
            raise ValueError("Expected a batch of frozen acoustic codes")
        table = self.table
        codes = codes.to(table.source.device)
        if zero:
            return torch.zeros_like(table.source.index_select(0, codes))
        if table.variant == "pooled":
            return table(codes)
        inputs = self.centroids.index_select(0, codes)
        anchor = self.bridge(inputs)
        direction = table.delta * (1 + table.delta.square().mean(-1, keepdim=True)).rsqrt()
        update = RADIUS * table.rms * direction[:, None, :]
        values = anchor + update.index_select(0, codes)
        if (
            values.shape != (len(codes), *table.source.shape[1:])
            or values.dtype != torch.float32
            or not torch.isfinite(values).all()
        ):
            raise ValueError("Unexpected projected prompt")
        return values

    def inject(self, ids, embeddings, slots, zero=False):
        native_span(ids)
        audio = self(slots, zero)
        valid = torch.ones(audio.shape[:2], device=audio.device, dtype=torch.bool)
        return inject_soft_audio_embeddings(ids, embeddings, audio, valid)
