from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Geometry:
    stem: int = 512
    width: int = 768
    heads: int = 12
    prefix: int = 10
    history: int = 32
    groups: int = 16
    kernel: int = 19
    rank: int = 16

    def __post_init__(self):
        if (
            min(vars(self).values()) < 1
            or self.kernel < 3
            or self.kernel % 2 != 1
            or self.width % self.heads
            or self.width % self.groups
        ):
            raise ValueError("Invalid attention or position geometry")


@dataclass(frozen=True)
class ChunkState:
    tails: tuple[Tensor, ...]
    memory: tuple[tuple[Tensor, Tensor], ...]


def slopes(heads: int) -> Tensor:
    n = 1 << (heads.bit_length() - 1)
    base = [2 ** (-8 * i / n) for i in range(1, n + 1)]
    interleaved = [2 ** (-4 * (2 * i + 1) / n) for i in range(heads - n)]
    return torch.tensor(base + interleaved, dtype=torch.float32)


class RelativeBias(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape
        self.scale = nn.Parameter(torch.ones(1, shape.heads, 1, 1))
        self.register_buffer("rates", slopes(shape.heads)[None, :, None, None], persistent=False)

    def forward(self, time, lengths, causal, tail_only=False):
        p = self.shape.prefix
        col = torch.arange(-p, time, device=self.scale.device)
        row = (col[-4:] if tail_only else col)[:, None]
        distance = (row - col).abs().masked_fill((row < 0) | (col < 0), 0)
        bias = self.rates * (-distance) * self.scale.clamp_min(0)
        if causal and not tail_only:
            lag = row // 4 - col // 4
            forbidden = (col >= 0) & ((row < 0) | (lag < 0) | (lag > self.shape.history))
            bias = bias.masked_fill(forbidden, -torch.inf)
        if lengths is not None:
            bias = bias.masked_fill(col >= lengths[:, None, None, None], -torch.inf)
        return bias


class UpdateLinear(nn.Linear):
    def __init__(self, layer, rank):
        super().__init__(
            layer.in_features,
            layer.out_features,
            bias=True,
            device=layer.weight.device,
            dtype=layer.weight.dtype,
        )
        self.weight = layer.weight
        self.bias = layer.bias
        kw = {"bias": False, "device": layer.weight.device, "dtype": layer.weight.dtype}
        self.down = nn.Linear(layer.in_features, rank, **kw)
        self.up = nn.Linear(rank, layer.out_features, **kw)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return super().forward(x) + self.up(self.down(x))

    @torch.no_grad()
    def merged(self):
        out = nn.Linear(
            self.in_features, self.out_features, device=self.weight.device, dtype=self.weight.dtype
        )
        out.weight.copy_(self.weight + self.up.weight @ self.down.weight)
        out.bias.copy_(self.bias)
        return out.requires_grad_(False)


class Attention(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape
        self.qkv = nn.Linear(shape.width, shape.width * 3)
        self.proj = nn.Linear(shape.width, shape.width)

    def forward(self, x, bias, past=None, stream=False):
        batch, time, width = x.shape
        shape = self.shape
        head = width // shape.heads
        q, k, v = (
            self.qkv(x).reshape(batch, time, 3, shape.heads, head).permute(2, 0, 3, 1, 4).unbind(0)
        )
        if past is not None:
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        scores = (q * head**-0.5) @ k.transpose(-2, -1)
        prob = (scores.float() + bias).softmax(-1).to(v.dtype)
        output = self.proj((prob @ v).transpose(1, 2).reshape(batch, time, width))
        if not stream:
            return output, None
        keep = min(k.shape[2] - shape.prefix, shape.history * 4)
        return output, tuple(
            torch.cat((t[:, :, : shape.prefix], t[:, :, -keep:]), 2).detach() for t in (k, v)
        )


class Mlp(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class ContextBlock(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.norm1 = nn.LayerNorm(shape.width)
        self.attn = Attention(shape)
        self.norm2 = nn.LayerNorm(shape.width)
        self.mlp = Mlp(shape.width)

    def forward(self, x, bias, past=None, stream=False):
        update, cache = self.attn(x, bias, past, stream)
        x = self.norm1(x + update)
        return self.norm2(x + self.mlp(x)), cache


class Context(nn.Module):
    def __init__(self, shape, causal):
        super().__init__()
        self.shape = shape
        self.causal = causal
        self.project_norm = nn.LayerNorm(shape.stem)
        self.project = nn.Linear(shape.stem, shape.width)
        k = shape.kernel // 2 + 1 if causal else shape.kernel
        self.position = nn.ModuleList(
            [nn.Conv1d(shape.width, shape.width, k, groups=shape.groups) for _ in range(5)]
        )
        self.input_norm = nn.LayerNorm(shape.width)
        self.prefix = nn.Parameter(torch.randn(1, shape.prefix, shape.width))
        self.bias = RelativeBias(shape)
        self.blocks = nn.ModuleList([ContextBlock(shape) for _ in range(12)])

    def _positions(self, x, valid, state, stream):
        h = x.transpose(1, 2)
        tails = []
        pad = self.shape.kernel // 2
        for i, conv in enumerate(self.position):
            if valid is not None:
                h = h.masked_fill(~valid[:, None], 0)
            window = (
                F.pad(h, (pad, 0 if self.causal else pad))
                if state is None
                else torch.cat((state.tails[i], h), -1)
            )
            if stream:
                tails.append(window[:, :, -pad:].detach().clone())
            h = conv(window).transpose(1, 2)
            h = F.gelu(F.layer_norm(h, (self.shape.width,))).transpose(1, 2)
        return x + h.transpose(1, 2), tuple(tails)

    def _encode(self, features, lengths=None, state=None, stream=False):
        shape = self.shape
        if (
            features.ndim != 3
            or features.shape[2] != shape.stem
            or not features.shape[0]
            or not features.shape[1]
            or features.shape[1] % 4
        ):
            raise ValueError("Expected batches of complete four-frame chunks")
        n, time, _ = features.shape
        valid = None
        if lengths is not None:
            if (
                lengths.shape != (n,)
                or lengths.dtype not in (torch.int32, torch.int64)
                or ((lengths < 4) | (lengths > time) | (lengths % 4 != 0)).any()
            ):
                raise ValueError("Invalid length or chunk boundary")
            valid = torch.arange(time, device=features.device)[None] < lengths[:, None]
        h = self.project(self.project_norm(features))
        h, tails = self._positions(h, valid, state, stream)
        old = 0 if state is None else state.memory[0][0].shape[2] - shape.prefix
        bias = self.bias(old + time, lengths, self.causal, tail_only=state is not None)
        p = shape.prefix if state is None else 0
        if p:
            h = torch.cat((self.prefix.expand(n, -1, -1), h), 1)
        h = self.input_norm(h)
        outputs = []
        memory = []
        for index, block in enumerate(self.blocks):
            h, cache = block(h, bias, None if state is None else state.memory[index], stream)
            if stream:
                memory.append(cache)
            if index in (3, 7, 11):
                part = h[:, p:]
                outputs.append(part if valid is None else part.masked_fill(~valid.unsqueeze(-1), 0))
        return tuple(outputs), ChunkState(tails, tuple(memory)) if stream else None

    def forward(self, features, lengths=None):
        return self._encode(features, lengths)[0]


def original_name(name):
    root = "modality_encoders.AUDIO."
    head, _, tail = name.partition(".")
    if head == "prefix":
        return root + "extra_tokens"
    if head == "bias":
        return root + "alibi_scale"
    if head == "blocks":
        index, _, key = tail.partition(".")
        layer = int(index)
        return (
            f"{root}context_encoder.blocks.{layer}.{key}"
            if layer < 4
            else f"blocks.{layer - 4}.{key}"
        )
    if head == "position":
        index, _, key = tail.partition(".")
        return f"{root}relative_positional_encoder.{int(index) + 1}.0.{key}"
    parts = {
        "project_norm": "project_features.1",
        "project": "project_features.2",
        "input_norm": "context_encoder.norm",
    }
    return root + parts[head] + "." + tail


class OfflineContext(Context):
    def __init__(self, shape=Geometry()):
        super().__init__(shape, causal=False)

    @classmethod
    def from_ssl(cls, weights, shape=Geometry()):
        model = cls(shape)
        params = {}
        for key, target in model.state_dict().items():
            source = original_name(key)
            if source not in weights:
                raise ValueError(f"Missing SSL parameter {source}")
            value = weights[source]
            if key == "bias.scale":
                value = value.squeeze(0)
            if value.shape != target.shape:
                raise ValueError(f"Incorrect shape for {key}")
            params[key] = value
        model.load_state_dict(params)
        return model.requires_grad_(False).eval()


class CausalContext(Context):
    def __init__(self, shape=Geometry()):
        super().__init__(shape, causal=True)

    def _check(self, x, state):
        g = self.shape
        n = x.shape[0]
        if (
            len(state.tails) != len(self.position)
            or len(state.memory) != len(self.blocks)
            or any(t.shape != (n, g.width, g.kernel // 2) for t in state.tails)
        ):
            raise ValueError("Wrong number or shape of tails and attention layers")
        memory_length = state.memory[0][0].shape[2]
        expected = (n, g.heads, memory_length, g.width // g.heads)
        frames = memory_length - g.prefix
        if (
            frames % 4
            or not 4 <= frames <= g.history * 4
            or any(
                len(pair) != 2 or any(t.shape != expected for t in pair) for pair in state.memory
            )
        ):
            raise ValueError("Cache geometry changed during stream")

    @torch.no_grad()
    def step(self, features, state=None):
        if features.ndim != 3 or features.shape[1] != 4:
            raise ValueError("Supply one tick of four frames")
        if state is not None:
            self._check(features, state)
        return self._encode(features, state=state, stream=True)

    def adaptation(self):
        return {k: p.detach().cpu().clone() for k, p in self.named_parameters() if p.requires_grad}


def projections(block):
    return ((block.attn, "qkv"), (block.attn, "proj"), (block.mlp, "fc1"), (block.mlp, "fc2"))


def convert(teacher: OfflineContext) -> CausalContext:
    g = teacher.shape
    student = CausalContext(g)
    state = teacher.state_dict()
    for name, weight in state.items():
        if name.startswith("position.") and name.endswith(".weight"):
            state[name] = weight[:, :, : g.kernel // 2 + 1]
    student.load_state_dict(state)
    student.requires_grad_(False)
    for layer in student.modules():
        if isinstance(layer, (nn.LayerNorm, nn.Conv1d, RelativeBias)):
            layer.requires_grad_(True)
    student.prefix.requires_grad_(True)
    for block in student.blocks:
        for parent, key in projections(block):
            setattr(parent, key, UpdateLinear(getattr(parent, key), g.rank))
    return student


@torch.no_grad()
def load_adaptation(model, values):
    targets = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not targets or targets.keys() != values.keys():
        raise ValueError("Expected complete acoustic adaptation")
    for k, t in targets.items():
        value = values[k]
        if t.shape != value.shape or value.dtype != t.dtype or not torch.isfinite(value).all():
            raise ValueError(f"Invalid acoustic adaptation {k}")
    for k, t in targets.items():
        t.copy_(values[k])


def merge(model):
    for block in model.blocks:
        for parent, key in projections(block):
            projection = getattr(parent, key)
            if isinstance(projection, UpdateLinear):
                setattr(parent, key, projection.merged())
    return model.requires_grad_(False).eval()
