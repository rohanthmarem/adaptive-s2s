import torch
from torch import nn

from .affect_tokens import AFFECTS, SLOTS, native_span
from .qwen_audio_bridge import inject_soft_audio_embeddings

VARIANTS = ("transfer", "reverse", "pooled", "shared", "uniform")
RADIUS = 0.25


class SpeechPrompt(nn.Module):
    def __init__(self, source, variant):
        super().__init__()
        if (
            variant not in VARIANTS
            or not isinstance(source, torch.Tensor)
            or source.ndim != 3
            or source.shape[:2] != (len(AFFECTS), SLOTS)
            or not source.shape[-1]
            or source.dtype != torch.float32
            or not torch.isfinite(source).all()
        ):
            raise ValueError("Expected a projected template per delivery")
        self.variant = variant
        self.register_buffer("source", source.detach().clone())
        norms = self.anchor().square().mean(-1, keepdim=True).sqrt()
        if not torch.isfinite(norms).all() or torch.any(norms < 1e-6):
            raise ValueError("Invalid acoustic template scale")
        self.register_buffer("rms", norms, persistent=False)
        rows = 1 if variant == "shared" else len(AFFECTS)
        self.delta = nn.Parameter(source.new_zeros(rows, source.shape[-1]))

    @property
    def trainable(self):
        return self.delta.numel()

    def anchor(self):
        if self.variant == "pooled":
            return self.source.mean(0, keepdim=True).expand_as(self.source)
        return self.source

    def values(self):
        direction = self.delta * (1 + self.delta.square().mean(-1, keepdim=True)).rsqrt()
        return self.anchor() + RADIUS * self.rms * direction[:, None, :]

    def forward(self, codes, zero=False):
        if (
            codes.ndim != 1
            or not len(codes)
            or codes.dtype not in (torch.int32, torch.int64)
            or torch.any((codes < 0) | (codes >= len(AFFECTS)))
        ):
            raise ValueError("Expected one delivery code per request")
        values = self.values().index_select(0, codes.to(self.delta.device))
        return torch.zeros_like(values) if zero else values

    def inject(self, ids, embeddings, slots, zero=False):
        native_span(ids)
        audio = self(slots, zero)
        valid = torch.ones(audio.shape[:2], device=audio.device, dtype=torch.bool)
        return inject_soft_audio_embeddings(ids, embeddings, audio, valid)

    def export(self):
        return {
            "variant": self.variant,
            "radius": RADIUS,
            "labels": AFFECTS,
            "source": self.source.detach().cpu().clone(),
            "delta": self.delta.detach().cpu().clone(),
        }

    @classmethod
    def restore(cls, record):
        if (
            set(record) != {"variant", "radius", "labels", "source", "delta"}
            or record["radius"] != RADIUS
            or record["labels"] != AFFECTS
        ):
            raise ValueError("Changed speech prompt contract")
        layer = cls(record["source"], record["variant"])
        delta = record["delta"]
        if (
            not isinstance(delta, torch.Tensor)
            or delta.shape != layer.delta.shape
            or delta.dtype != torch.float32
            or not torch.isfinite(delta).all()
        ):
            raise ValueError("Invalid speech prompt correction")
        with torch.no_grad():
            layer.delta.copy_(delta)
        return layer.eval()
