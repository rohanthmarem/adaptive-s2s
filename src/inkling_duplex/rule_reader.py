import math

import torch
from torch import nn
from torch.nn import functional as F


EMBED = 1024
WIDTH = 128
HEADS = 4
MAX_TOKENS = 192


def _dense(value):
    return isinstance(value, torch.Tensor) and value.layout == torch.strided and not value.is_meta


def validate(embedding, ids, prior, current, cue):
    if (
        not _dense(embedding)
        or embedding.ndim != 2
        or embedding.shape[1] != EMBED
        or not len(embedding)
        or embedding.dtype != torch.float16
    ):
        raise ValueError("Expected a frozen FP16 vocabulary table of width 1024")
    if not _dense(ids) or ids.ndim != 2 or not ids.numel() or ids.shape[1] > MAX_TOKENS:
        raise ValueError("Expected nonempty prompts up to 192 tokens")
    for x, shape, dtype in (
        (ids, ids.shape, torch.int64),
        (prior, ids.shape, torch.bool),
        (current, ids.shape, torch.bool),
        (cue, (len(ids),), torch.int64),
    ):
        if not _dense(x) or x.shape != shape or x.dtype != dtype or x.device != embedding.device:
            raise ValueError("Expected aligned token IDs, user masks and cue IDs")

    positions = torch.arange(ids.shape[1], device=ids.device)
    masks = torch.stack((prior, current), dim=1)
    starts = torch.where(masks, positions, ids.shape[1]).amin(dim=-1)
    sizes = masks.sum(dim=-1)
    ends = starts + sizes
    spans = (starts[..., None] <= positions) & (positions < ends[..., None])
    lengths = (ids >= 0).sum(dim=-1)
    if not (
        ((ids >= -1) & (ids < len(embedding))).all()
        & ((ids >= 0) == (positions < lengths[:, None])).all()
        & (masks == spans).all()
        & (sizes > 0).all()
        & (ends[:, 0] <= starts[:, 1]).all()
        & (ends[:, 1] <= lengths).all()
        & ((cue >= 0) & (cue <= 2)).all()
    ):
        raise ValueError("Expected right padding, two ordered contiguous user spans and cue 0–2")
    return starts, sizes


def _turns(embedding, ids, starts, sizes):
    offsets = torch.arange(int(sizes.max()), device=ids.device)
    active = offsets < sizes[..., None]
    indices = starts[..., None] + torch.where(active, offsets, 0)
    tokens = ids.gather(1, indices.flatten(1)).reshape(-1, len(offsets))
    x = F.embedding(tokens, embedding.detach()).float()
    x.mul_(torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6))
    return x, active.flatten(0, 1)


def _positions(length, device):
    frequency = torch.arange(0, WIDTH, 2, device=device, dtype=torch.float32)
    phase = torch.arange(length, device=device, dtype=torch.float32)[:, None] * torch.exp(
        frequency * (-math.log(10000) / WIDTH)
    )
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1) * 0.05


class _GatedConv(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(WIDTH, dtype=torch.float32)
        self.kernel = nn.Linear(5 * WIDTH, 2 * WIDTH, bias=False, dtype=torch.float32)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, active):
        batch, length, width = x.shape
        values = self.norm(x).masked_fill(~active[..., None], 0)
        edge = values.new_zeros((batch, 2 * self.dilation, width))
        padded = torch.cat((edge, values, edge), dim=1)
        taps = [
            padded[:, start:start + length] for start in range(0, 5 * self.dilation, self.dilation)
        ]
        update = F.glu(self.kernel(torch.cat(taps, dim=-1)), dim=-1)
        return (x + self.dropout(update)).masked_fill(~active[..., None], 0)


def _read(x, active, query, value):
    scores = x @ query.transpose(-1, -2)
    weights = scores.masked_fill(~active[..., None], -torch.inf).softmax(dim=1)
    return (weights * F.linear(x, value)).sum(dim=(1, 2)) / math.sqrt(HEADS)


class RuleReader(nn.Module):
    def __init__(self, *, seed):
        super().__init__()
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Expected an unsigned 64-bit seed")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self.project = nn.Linear(EMBED, WIDTH, bias=False, dtype=torch.float32)
            self.blocks = nn.ModuleList(_GatedConv(d) for d in (1, 2, 4))
            self.norm = nn.LayerNorm(WIDTH, dtype=torch.float32)
            scale = math.sqrt(WIDTH)
            self.query = nn.Parameter(torch.randn(5, HEADS, WIDTH, dtype=torch.float32) / scale)
            self.value = nn.Parameter(torch.randn(2, HEADS, WIDTH, dtype=torch.float32) / scale)
            self.bias = nn.Parameter(torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32))

    def forward(self, embedding, ids, prior, current, cue):
        starts, sizes = validate(embedding, ids, prior, current, cue)
        if any(p.device != ids.device or p.dtype != torch.float32 for p in self.parameters()):
            raise ValueError("Expected FP32 reader parameters on the input device")
        with torch.autocast(ids.device.type, enabled=False):
            frozen, active = _turns(embedding, ids, starts, sizes)
            x = self.project(frozen) + _positions(frozen.shape[1], ids.device)
            for block in self.blocks:
                x = block(x, active)
            old, new = self.norm(x).unflatten(0, (len(ids), 2)).unbind(dim=1)
            first, last = active.unflatten(0, (len(ids), 2)).unbind(dim=1)
            selector = (cue[:, None] == torch.arange(3, device=ids.device)).float()
            query = (selector @ self.query[:3].flatten(1)).view(len(ids), HEADS, WIDTH)
            history = _read(old, first, query, self.value[0]) + self.bias[0]
            latest = _read(new, last, self.query[3], self.value[0]) + self.bias[1]
            switch = _read(new, last, self.query[4], self.value[1]) + self.bias[2]
            logits = torch.lerp(history, latest, switch.sigmoid())
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite rule reader output")
            return logits

    def export(self):
        return {k: v.detach().to("cpu", copy=True) for k, v in self.state_dict().items()}

    @classmethod
    def restore(cls, state):
        model = cls(seed=0)
        expected = model.state_dict()
        if not isinstance(state, dict) or state.keys() != expected.keys() or any(
            not _dense(value)
            or value.shape != expected[name].shape
            or value.dtype != torch.float32
            or not value.isfinite().all()
            for name, value in state.items()
        ):
            raise ValueError("Invalid frozen-embedding reader checkpoint")
        model.load_state_dict(state, strict=True)
        return model
