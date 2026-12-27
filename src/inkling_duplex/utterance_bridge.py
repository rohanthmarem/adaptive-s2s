from dataclasses import asdict, dataclass
from math import isfinite, sqrt

import torch
from torch import nn

from .qwen_audio_bridge import inject_soft_audio_embeddings


@dataclass(frozen=True)
class SlotConfig:
    width: int
    slots: int
    hidden: int
    embedding: int
    pad: int

    def __post_init__(self):
        if min(self.width, self.slots, self.hidden, self.embedding) < 1 or self.pad < 0:
            raise ValueError("Invalid audio prefix dimensions")


class UtteranceBridge(nn.Module):
    def __init__(self, cfg, blocks=0, centers=0):
        super().__init__()
        self.cfg = cfg
        if (
            blocks < 0
            or (blocks == 0 and centers != 0)
            or (blocks and (cfg.width % blocks or not 2 <= centers <= 256))
        ):
            raise ValueError("Invalid product embedding shape")
        block_width = cfg.width // blocks if blocks else 0
        self.register_buffer("center", torch.zeros(cfg.width))
        self.register_buffer("scale", torch.ones(cfg.width))
        self.register_buffer("groups", torch.empty((blocks, block_width), dtype=torch.long))
        self.register_buffer("vectors", torch.empty((blocks, centers, block_width)))
        self.first = nn.Linear(cfg.width, cfg.hidden)
        self.project = nn.Sequential(
            nn.GELU(), nn.LayerNorm(cfg.hidden), nn.Linear(cfg.hidden, cfg.embedding)
        )

    @property
    def trainable(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    @torch.no_grad()
    def create(cls, cfg, training, vocabulary, rms):
        if (
            training.ndim != 3
            or not len(training)
            or training.size(1) != cfg.slots
            or not isfinite(rms)
            or rms <= 0
        ):
            raise ValueError("Invalid audio prefix initialization")
        if vocabulary is None:
            if training.size(2) != cfg.width or not torch.is_floating_point(training):
                raise ValueError("Expected continuous slots")
            model = cls(cfg)
            values = training.cpu().float()
        else:
            if len(vocabulary.mean) != cfg.width:
                raise ValueError("Codebook and encoder widths do not match")
            model = cls(cfg, *vocabulary.vectors.shape[:2])
            groups = torch.from_numpy(vocabulary.permutation).view_as(model.groups)
            model.groups.copy_(groups)
            mu = torch.from_numpy(vocabulary.mean)[groups]
            scale = torch.from_numpy(vocabulary.scale)[groups]
            model.vectors.copy_(torch.from_numpy(vocabulary.vectors) * scale[:, None] + mu[:, None])
            values = torch.from_numpy(vocabulary.decode(training.cpu().numpy()))
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite training features")
        model.center.copy_(values.mean((0, 1)))
        model.scale.copy_(values.std((0, 1), correction=0).clamp_min(1e-5))
        nn.init.normal_(model.project[-1].weight, std=rms / sqrt(cfg.hidden))
        nn.init.zeros_(model.project[-1].bias)
        return model

    def tables(self):
        if not len(self.groups):
            raise ValueError("Expected a discrete prefix")
        x = self.vectors - self.center[self.groups][:, None]
        normalized = x / self.scale[self.groups][:, None]
        return normalized @ self.first.weight.T[self.groups]

    def forward(self, slots, zero=False):
        if slots.ndim != 3 or slots.size(1) != self.cfg.slots:
            raise ValueError("Wrong number of audio slots")
        if len(self.groups):
            if (
                slots.dtype != torch.uint8
                or slots.size(2) != len(self.groups)
                or (self.vectors.size(1) < 256 and torch.any(slots >= self.vectors.size(1)))
            ):
                raise ValueError("Expected valid acoustic token bytes")
            blocks = torch.arange(len(self.groups), device=slots.device)
            hidden = self.tables()[blocks, slots.long()].sum(2) + self.first.bias
        else:
            if not torch.is_floating_point(slots) or slots.size(2) != self.cfg.width:
                raise ValueError("Expected continuous audio features")
            hidden = self.first((slots - self.center) / self.scale)
        if zero:
            hidden = self.first.bias.expand_as(hidden)
        return self.project(hidden)

    def inject(self, ids, embeddings, slots, zero=False):
        soft = self(slots, zero=zero)
        valid = torch.ones(soft.shape[:2], device=soft.device, dtype=torch.bool)
        return inject_soft_audio_embeddings(
            ids, embeddings, soft, valid, audio_pad_id=self.cfg.pad
        )

    def export(self):
        return {
            "config": asdict(self.cfg),
            "weights": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }

    @classmethod
    def restore(cls, record):
        weights = record["weights"]
        cfg = SlotConfig(**record["config"])
        model = cls(cfg, *weights["vectors"].shape[:2])
        model.load_state_dict(weights, strict=True)
        if (
            not all(torch.isfinite(v).all() for v in model.state_dict().values())
            or torch.any(model.scale <= 0)
            or (
                len(model.groups) and not torch.equal(
                    model.groups.flatten().sort().values, torch.arange(cfg.width)
                )
            )
        ):
            raise ValueError("Invalid trained token bridge")
        return model.eval()
