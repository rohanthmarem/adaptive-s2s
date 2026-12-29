from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .acoustic_generation import _lengths
from .affect_tokens import AFFECTS, SLOTS, native_span
from .qwen_audio_bridge import QWEN35_AUDIO_END_ID, QWEN35_AUDIO_PAD_ID, QWEN35_AUDIO_START_ID


ARMS = ("context", "exchange", "pooled", "shift")
MARKERS = (QWEN35_AUDIO_START_ID, QWEN35_AUDIO_PAD_ID, QWEN35_AUDIO_END_ID)


def text_ids(ids, pad):
    native_span(ids)
    lengths = _lengths(ids, pad)
    start, slot, end = MARKERS
    keep = (ids != start) & (ids != slot) & (ids != end)
    text = ids[keep].reshape(len(ids), -1)
    if not torch.equal(_lengths(text, pad), lengths - SLOTS - 2):
        raise ValueError("Unexpected change in prompt length")
    return text


@torch.no_grad()
def train_anchor(model, layer, prompts, pad):
    embed = model.get_input_embeddings()
    positions = (_lengths(prompts, pad) - 1).to(embed.weight.device)
    values = []

    def capture(module, args, kwargs):
        rows = torch.arange(len(prompts), device=positions.device)
        state = args[0] if args else kwargs["hidden_states"]
        values.append(state[rows, positions].float().mean(0))

    with model.model.layers[layer].register_forward_pre_hook(capture, with_kwargs=True):
        model.model(inputs_embeds=embed(prompts.to(positions.device)), use_cache=False)
    if len(values) != 1 or not torch.isfinite(values[0]).all():
        raise ValueError("Expected one frozen training context")
    return values[0]


class PromptEdit(nn.Module):
    def __init__(self, arm, layer, pad, anchor, rank, seed):
        super().__init__()
        if arm not in ARMS or anchor.ndim != 1 or not 0 < rank <= anchor.numel():
            raise ValueError("Invalid intervention")
        self.arm, self.layer, self.pad = arm, layer, pad
        self.register_buffer("anchor", anchor.detach().float().clone())
        rng = torch.Generator().manual_seed(seed)
        width = anchor.numel()
        self.read = nn.Parameter(torch.randn(rank, width, generator=rng, dtype=torch.float32) / width**0.5)
        self.codes = nn.Parameter(torch.randn(len(AFFECTS), rank, generator=rng, dtype=torch.float32))
        self.write = nn.Parameter(torch.zeros(width, rank, dtype=torch.float32))
        self.pending = None
        self.counts = None
        self.cached_batch = 0

    def forward(self, hidden, codes):
        context = self.anchor.expand_as(hidden) if self.arm == "shift" else hidden.float()
        delivery = self.codes.index_select(0, codes)
        if self.arm == "pooled":
            delivery = self.codes.mean(0).expand_as(delivery)
        projected = F.linear(context, F.normalize(self.read, dim=1))
        return F.linear(projected * delivery, self.write)

    def inject(self, ids, embeddings, slots, zero=False):
        if self.counts is None or self.pending is not None:
            raise RuntimeError("Expected exactly one request per prefill")
        if (
            slots.shape != (len(ids),)
            or slots.dtype != torch.long
            or embeddings.shape != (*ids.shape, self.anchor.numel())
            or torch.any((slots < 0) | (slots >= len(AFFECTS)))
            or any(torch.any(ids == marker) for marker in MARKERS)
        ):
            raise ValueError("Expected aligned text and one valid delivery per prompt")
        self.pending = (_lengths(ids, self.pad) - 1, slots, zero)
        return embeddings

    def _prefill(self, module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        batch, length, width = hidden.shape
        if self.pending is None:
            if length != 1 or self.cached_batch != batch:
                raise RuntimeError("Unmatched decoder input")
            self.counts["cached"] += batch
            return
        positions, codes, zero = self.pending
        self.pending = None
        longest = int(positions.max()) + 1
        if batch != len(codes) or width != self.anchor.numel() or length < longest:
            raise ValueError("Decoder and prompt positions differ")
        greedy = length == longest
        if greedy and not torch.all(positions == length - 1):
            raise ValueError("Greedy prefill requires equal prompt lengths")
        self.cached_batch = batch if greedy else 0
        kind = "greedy" if greedy else "teacher"
        self.counts[kind] += batch
        self.counts[kind + "_positions"] += int(positions.sum())
        if zero:
            self.counts["bypass"] += batch
            return
        rows = torch.arange(batch, device=hidden.device)
        state = hidden[rows, positions]
        result = hidden.clone()
        result[rows, positions] = (state.float() + self(state, codes)).to(hidden.dtype)
        if args:
            return (result, *args[1:]), kwargs
        return args, kwargs | {"hidden_states": result}

    @contextmanager
    def attached(self, model):
        if self.counts is not None:
            raise RuntimeError("Intervention already attached")
        block = model.model.layers[self.layer]
        keys = ("teacher", "teacher_positions", "greedy", "greedy_positions", "cached", "bypass")
        self.counts = dict.fromkeys(keys, 0)
        try:
            with block.register_forward_pre_hook(self._prefill, with_kwargs=True):
                yield self.counts
                if self.pending is not None:
                    raise RuntimeError("Prefill skipped the selected layer")
        finally:
            self.counts = self.pending = None
            self.cached_batch = 0
