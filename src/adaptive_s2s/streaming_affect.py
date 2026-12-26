from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class EncoderConfig:
    features: int = 42
    width: int = 256
    layers: int = 8
    heads: int = 4
    expansion: int = 3
    kernel: int = 5
    dropout: float = 0.12
    pool_width: int = 0

    def __post_init__(self):
        if self.pool_width < 0 or self.layers < 1 or self.kernel < 2 or self.heads < 1 or self.width % self.heads:
            raise ValueError("Invalid streaming encoder dimensions")


class LayerState(NamedTuple):
    keys: Tensor
    values: Tensor
    past: Tensor


class CausalLayer(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.context = cfg.kernel - 1
        self.local_norm = nn.LayerNorm(d)
        self.local = nn.Conv1d(d, d, cfg.kernel, groups=d)
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.project = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, cfg.expansion * d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.expansion * d, d),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, state: LayerState | None = None) -> tuple[Tensor, LayerState]:
        b, n, d = x.shape
        local = self.local_norm(x).transpose(1, 2)
        local = F.pad(local, (self.context, 0)) if state is None else torch.cat((state.past, local), -1)
        x = x + self.drop(F.silu(self.local(local).transpose(1, 2)))
        q, k, v = self.qkv(self.norm(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        mask = None
        if state is not None:
            k = torch.cat((state.keys, k), 2)
            v = torch.cat((state.values, v), 2)
            if n > 1:
                mask = torch.ones(n, k.size(2), dtype=torch.bool, device=x.device).tril(state.keys.size(2))
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=state is None)
        x = x + self.drop(self.project(h.transpose(1, 2).reshape(b, n, d)))
        x = x + self.drop(self.ff(x))
        return x, LayerState(k, v, local[:, :, -self.context :].clone())


class LocalAdapter(nn.Module):
    def __init__(self, width: int, hidden: int, dropout: float):
        super().__init__()
        self.up = nn.Linear(width, hidden)
        self.local = nn.Conv1d(hidden, hidden, 5, groups=hidden)
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Linear(hidden, width)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, h):
        x = F.silu(self.up(h))
        z = self.local(F.pad(x.transpose(1, 2), (4, 0))).transpose(1, 2)
        return h + self.down(self.dropout(x + F.silu(z)))


class AttentivePool(nn.Module):
    def __init__(self, width: int, hidden: int = 0, dropout: float = 0):
        super().__init__()
        self.adapter = LocalAdapter(width, hidden, dropout) if hidden else None
        self.score = nn.Sequential(nn.Linear(width, width // 4), nn.Tanh(), nn.Linear(width // 4, 1))
        self.output = nn.LayerNorm(width * 2)

    def forward(self, h: Tensor, valid: Tensor) -> Tensor:
        if self.adapter is not None:
            h = self.adapter(h.masked_fill(~valid.unsqueeze(-1), 0))
        score = self.score(h).squeeze(-1).float().masked_fill(~valid, -torch.inf)
        alpha = F.softmax(score, dim=1).unsqueeze(-1)
        mean = (alpha * h).sum(1)
        variance = (alpha * (h.float() - mean[:, None]).square()).sum(1)
        return self.output(torch.cat((mean, (variance + 1e-5).sqrt()), -1))


class ConversationHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.readout = nn.Sequential(nn.LayerNorm(3 * width), nn.Linear(3 * width, 128), nn.SiLU(),
                                     nn.Dropout(0.2), nn.Linear(128, 9))

    def forward(self, h, valid):
        mask = valid[:, :, None]
        mean = (h * mask).sum(1) / mask.sum(1)
        peak = h.masked_fill(~mask, -torch.inf).amax(1)
        end = valid.long().cumsum(1).argmax(1)
        last = h[torch.arange(len(h), device=h.device), end]
        return self.readout(torch.cat((mean, peak, last), dim=1))


class StreamingAffect(nn.Module):
    def __init__(self, cfg: EncoderConfig = EncoderConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.register_buffer("center", torch.zeros(cfg.features))
        self.register_buffer("scale", torch.ones(cfg.features))
        self.frame = nn.Sequential(nn.Linear(cfg.features, d // 2), nn.LayerNorm(d // 2), nn.SiLU())
        self.down = nn.Sequential(nn.Linear(4 * (d // 2), d), nn.LayerNorm(d))
        self.layers = nn.ModuleList(CausalLayer(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.pool = AttentivePool(d, cfg.pool_width, cfg.dropout)
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(2 * d, 8))
        self.listener = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(2 * d, 8))

    def encode(self, frames: Tensor, state: tuple[LayerState, ...] | None = None) -> tuple[Tensor, tuple[LayerState, ...]]:
        if not torch.jit.is_tracing() and (frames.size(1) == 0 or frames.size(1) % 4):
            raise ValueError("Supply whole 80 ms ticks of four frames each")
        if state is not None and len(state) != len(self.layers):
            raise ValueError("One cache per layer required")
        h = self.frame((frames - self.center) / self.scale)
        x = self.down(h.reshape(h.shape[0], h.shape[1] // 4, -1))
        updated = []
        for i, layer in enumerate(self.layers):
            x, new = layer(x, None if state is None else state[i])
            updated.append(new)
        return self.norm(x), tuple(updated)

    def forward(self, frames: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        h, _ = self.encode(frames)
        pooled = self.pool(h, valid)
        return self.head(pooled), self.listener(pooled), pooled
