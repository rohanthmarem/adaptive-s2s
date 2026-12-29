from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log
from types import SimpleNamespace

import torch

from .timed_bridge import validate_mask


@dataclass(frozen=True)
class Rule:
    gain: float = 1.0
    relative: float = 0.1

    def __post_init__(self):
        if not isfinite(self.gain) or self.gain < 0 or not 0 < self.relative <= 1:
            raise ValueError("Invalid audio guidance strength or probability band")

    def scores(self, positive, reference, greedy):
        if (
            positive.shape != reference.shape
            or not positive.ndim
            or not positive.numel()
            or not positive.is_floating_point()
            or not reference.is_floating_point()
        ):
            raise ValueError("Expected matching branch logits")
        z = positive.float()
        weak = reference.float()
        joint = z + self.gain * (z - weak)
        if not torch.isfinite(joint).all():
            raise FloatingPointError("Nonfinite guidance scores")
        if greedy:
            eligible = z >= z.amax(-1, keepdim=True) + log(self.relative)
            return joint.masked_fill(~eligible, torch.finfo(joint.dtype).min)
        return joint


class Reference:
    def __init__(self, anchor, mode="clock"):
        if mode not in ("clock", "audio", "silent"):
            raise ValueError("Unknown reference branch")
        self.anchor = anchor
        self.mode = mode

    def inject(self, ids, embeddings, slots, zero=False):
        valid = validate_mask(slots)
        center = self.anchor.center
        if zero or slots.shape[-1] - len(center) not in (0, 5) or len(center) <= 4:
            raise ValueError("Missing original acoustic channels or invalid reference")
        speech = center[:-4].expand(*slots.shape[:2], -1) * valid.unsqueeze(-1)
        if self.mode == "audio":
            speech = slots[..., : len(center) - 4]
        neutral = torch.cat((speech, slots[..., -4:]), dim=-1)
        return self.anchor.inject(ids, embeddings, neutral, self.mode == "silent")


@dataclass(frozen=True)
class Branches:
    active: object
    reference: Reference

    def inject(self, ids, embeddings, slots, zero=False):
        if zero or embeddings.shape[-1] % 2:
            raise ValueError("Guidance requires two equal-width branches")
        left, right = embeddings.chunk(2, dim=-1)
        a = self.active.inject(ids, left.contiguous(), slots)
        b = self.reference.inject(ids, right.contiguous(), slots)
        return torch.cat((a, b), dim=-1)


class SharedTokens:
    def __init__(self, source):
        self.source = source
        self.weight = source.weight

    def __call__(self, ids):
        x = self.source(ids)
        return torch.cat((x, x), dim=-1)


@dataclass(frozen=True)
class GuidedLM:
    lm: object
    rule: Rule
    greedy: bool

    def get_input_embeddings(self):
        return SharedTokens(self.lm.get_input_embeddings())

    def get_output_embeddings(self):
        head = self.lm.get_output_embeddings()

        def project(hidden):
            pos, ref = hidden.chunk(2, dim=-1)
            return self.rule.scores(head(pos.contiguous()), head(ref.contiguous()), self.greedy)

        return project

    def model(self, *, inputs_embeds, use_cache, cache=None):
        if use_cache != self.greedy or inputs_embeds.shape[-1] % 2:
            raise ValueError("Require cached greedy or uncached full-vocabulary scoring")
        if cache is not None and (
            not use_cache
            or not isinstance(cache, tuple)
            or len(cache) != 2
            or any(x is None for x in cache)
            or cache[0] is cache[1]
        ):
            raise ValueError("Separate caches required")
        hidden = []
        updated = []
        for i, x in enumerate(inputs_embeds.chunk(2, dim=-1)):
            state = self.lm.model(
                inputs_embeds=x.contiguous(),
                use_cache=use_cache,
                cache=None if cache is None else cache[i],
            )
            hidden.append(state.last_hidden_state)
            if use_cache:
                updated.append(state.cache)
        if use_cache and (any(x is None for x in updated) or updated[0] is updated[1]):
            raise RuntimeError("Decoder failed to supply two independent caches")
        return SimpleNamespace(
            last_hidden_state=torch.cat(hidden, dim=-1), cache=tuple(updated) if use_cache else None
        )
