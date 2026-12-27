import math
from dataclasses import dataclass

import torch
from torch import nn

from .qwen_audio_bridge import QWEN35_AUDIO_PAD_ID, inject_soft_audio_embeddings

DELIVERIES = ("neutral", "happy", "sad", "frustrated", "sarcastic")
SLOTS = 8


@dataclass(frozen=True)
class TableConfig:
    embedding: int
    pad: int = QWEN35_AUDIO_PAD_ID


class DeliveryTokens(nn.Module):
    def __init__(self, width, rms):
        super().__init__()
        if type(width) is not int or width < 1 or not math.isfinite(rms) or rms <= 0:
            raise ValueError("Expected positive width and embedding scale")
        self.cfg = TableConfig(width)
        self.rms = float(rms)
        self.codes = nn.Parameter(torch.randn(len(DELIVERIES), SLOTS, width))

    @property
    def trainable(self):
        return self.codes.numel()

    def forward(self, posterior, zero=False):
        if (
            posterior.ndim != 2
            or posterior.shape[1] != len(DELIVERIES)
            or not len(posterior)
            or not torch.is_floating_point(posterior)
            or not torch.isfinite(posterior).all()
            or (posterior < 0).any()
            or torch.any((posterior.sum(1) - 1).abs() > 1e-5)
        ):
            raise ValueError("Expected one probability distribution per turn")
        if zero:
            return self.codes.new_zeros((len(posterior), SLOTS, self.cfg.embedding))
        power = self.codes.square().mean(-1, keepdim=True)
        scale = self.rms * power.clamp_min(1e-12).rsqrt()
        tokens = posterior.to(self.codes) @ (self.codes * scale).flatten(1)
        return tokens.view(-1, SLOTS, self.cfg.embedding)

    def inject(self, ids, embeddings, slots, zero=False):
        tokens = self(slots, zero)
        valid = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return inject_soft_audio_embeddings(
            ids, embeddings, tokens, valid, audio_pad_id=self.cfg.pad
        )

    def export(self):
        return {
            "codes": self.codes.detach().clone().cpu(),
            "width": self.cfg.embedding,
            "names": DELIVERIES,
            "rms": self.rms,
        }

    @classmethod
    def restore(cls, record):
        if set(record) != {"codes", "width", "names", "rms"} or record["names"] != DELIVERIES:
            raise ValueError("Unknown delivery table format")
        codes = record["codes"]
        if (
            not isinstance(codes, torch.Tensor)
            or codes.shape != (len(DELIVERIES), SLOTS, record["width"])
            or codes.dtype != torch.float32
            or not torch.isfinite(codes).all()
            or torch.any(codes.square().mean(-1) < 1e-12)
        ):
            raise ValueError("Malformed or empty token table")
        with torch.random.fork_rng(devices=[]):
            table = cls(record["width"], record["rms"])
        table.load_state_dict({"codes": codes})
        return table.eval()
