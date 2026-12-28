import math

import torch
from torch import nn

from .delivery_tokens import SLOTS, TableConfig
from .qwen_audio_bridge import QWEN35_AUDIO_PAD_ID, inject_soft_audio_embeddings

ORDER = ("tentative", "firm")


class CertaintyTokens(nn.Module):
    def __init__(self, width, rms, pad=QWEN35_AUDIO_PAD_ID):
        super().__init__()
        if (
            type(width) is not int
            or width < 1
            or type(pad) is not int
            or pad < 0
            or not isinstance(rms, (float, int))
            or not math.isfinite(rms)
            or rms <= 0
        ):
            raise ValueError("Invalid embedding width, token ID or scale")
        self.cfg = TableConfig(width, pad)
        self.rms = float(rms)
        self.codes = nn.Parameter(torch.randn(len(ORDER), SLOTS, width) * 0.02)

    def forward(self, posterior, zero=False):
        if (
            posterior.ndim != 2
            or not len(posterior)
            or posterior.shape[1] != len(ORDER)
            or not torch.is_floating_point(posterior)
            or not torch.isfinite(posterior).all()
            or torch.any(posterior < 0)
            or torch.any((posterior.sum(1) - 1).abs() > 1e-5)
        ):
            raise ValueError("Expected tentative and firm probabilities")
        if zero:
            return self.codes.new_zeros((len(posterior), SLOTS, self.cfg.embedding))
        code_rms = self.codes.square().mean(-1, keepdim=True).sqrt()
        if not torch.isfinite(code_rms).all() or (code_rms < 1e-7).any():
            raise ValueError("Invalid certainty codes")
        templates = self.codes * (self.rms / code_rms)
        return torch.einsum("bc,cse->bse", posterior.to(self.codes), templates)

    def inject(self, ids, embeddings, slots, zero=False):
        tokens = self(slots, zero=zero)
        mask = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        return inject_soft_audio_embeddings(
            ids, embeddings, tokens, mask, audio_pad_id=self.cfg.pad
        )

    def export(self):
        return {
            "order": ORDER,
            "width": self.cfg.embedding,
            "pad": self.cfg.pad,
            "rms": self.rms,
            "codes": self.codes.detach().cpu().clone(),
        }

    @classmethod
    def restore(cls, snapshot):
        if set(snapshot) != {"order", "width", "pad", "rms", "codes"} or snapshot["order"] != ORDER:
            raise ValueError("Unexpected certainty snapshot")
        tensor = snapshot["codes"]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.float32
            or tensor.shape != (len(ORDER), SLOTS, snapshot["width"])
        ):
            raise ValueError("Invalid certainty code shape")
        table = cls(snapshot["width"], snapshot["rms"], snapshot["pad"])
        with torch.no_grad():
            table.codes.copy_(tensor)
            table(torch.eye(len(ORDER)))
        return table
