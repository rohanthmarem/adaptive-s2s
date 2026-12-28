import math

import torch
from torch import nn
from torch.nn import functional as F


class StressBridge(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.markers = tuple(cfg["audio_start_pad_end"])
        self.pad = cfg["pad"]
        self.scale = cfg["scale"]
        self.width = cfg["embedding_dimension"]
        self.choices = tuple(cfg["choices"])
        if (
            len(self.markers) != 3
            or len(self.choices) != 3
            or len({*self.markers, self.pad, *self.choices}) != 7
            or min(*self.markers, self.pad, *self.choices) < 0
            or not 0 < self.scale < math.inf
            or min(self.width, cfg["hidden"]) < 1
        ):
            raise ValueError("Invalid word bridge geometry")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg["seed"])
            self.project = nn.Sequential(
                nn.Linear(1, cfg["hidden"]),
                nn.Tanh(),
                nn.Linear(cfg["hidden"], self.width, bias=False),
            )

    def forward(self, ids, embeddings, cues):
        if (
            ids.ndim != 2
            or not ids.numel()
            or ids.dtype not in (torch.int32, torch.int64)
            or embeddings.shape != (*ids.shape, self.width)
            or cues.shape != (len(ids), 5)
            or not cues.is_floating_point()
            or not torch.isfinite(cues).all()
            or cues.abs().max() > 6
        ):
            raise ValueError("Expected five bounded continuous emphasis readings")
        left, slot, right = (ids == marker for marker in self.markers)
        if (
            not torch.all(slot.sum(1) == 5)
            or slot[:, 0].any()
            or slot[:, -1].any()
            or not torch.equal(slot.roll(-1, 1), left)
            or not torch.equal(slot.roll(1, 1), right)
        ):
            raise ValueError("Unmatched or incomplete word slots")
        z = cues.float().unsqueeze(-1) / 3.0
        values = self.project(z) - self.project(torch.zeros_like(z))
        positions = torch.arange(1, 6, device=ids.device)
        select = slot.unsqueeze(-1) & (slot.cumsum(1).unsqueeze(-1) == positions)
        residual = select.float() @ values
        return embeddings + (residual * self.scale).to(embeddings.dtype)


def scores(lm, ids, bridge, cues):
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64) or not ids.numel():
        raise ValueError("Expected a padded token matrix")
    padding = ids == bridge.pad
    if padding[:, 0].any() or (padding[:, :-1] & ~padding[:, 1:]).any():
        raise ValueError("Right padding required")
    embeddings = lm.get_input_embeddings()(ids)
    x = bridge(ids, embeddings, cues)
    hidden = lm.model(inputs_embeds=x, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(ids), device=ids.device), (~padding).sum(1) - 1]
    full = lm.get_output_embeddings()(last).float()
    if not torch.isfinite(full).all():
        raise FloatingPointError("Nonfinite full vocabulary logits")
    return full


def loss(logits, labels, choices, weight):
    if (
        logits.ndim != 2
        or not len(logits)
        or len(logits) % 2
        or labels.shape != (len(logits),)
        or labels.dtype != torch.long
        or choices.dtype != torch.long
        or choices.shape != (3,)
        or not 0 <= weight < math.inf
        or labels.min() < 0
        or labels.max() > 2
        or choices.min() < 0
        or choices.max() >= logits.size(1)
    ):
        raise ValueError("Expected paired three-way word choices")
    target = choices[labels]
    own = F.cross_entropy(logits, target)
    paired = target.view(-1, 2)
    if not weight:
        return own
    different = paired[:, 0] != paired[:, 1]
    if not different.any():
        raise ValueError("Missing informative language pairs")
    relative = logits.gather(1, paired.repeat_interleave(2, dim=0)).view(-1, 2, 2)
    gap = relative[:, :, 0] - relative[:, :, 1]
    margin = (gap[:, 0] - gap[:, 1]) * 0.5
    return own + weight * F.softplus(-margin[different]).mean()
