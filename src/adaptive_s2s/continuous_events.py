from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class LeftContext(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.pad = 2 * dilation
        self.dropout = nn.Dropout(0.12)

    def forward(self, values, valid):
        z = self.norm(values)
        if valid is not None:
            z = z.masked_fill(~valid[..., None], 0)
        z = self.conv(F.pad(z.transpose(1, 2), (self.pad, 0)))
        return values + self.dropout(F.gelu(z.transpose(1, 2)))


class CueHead(nn.Module):
    def __init__(self, width, name, channels=64):
        super().__init__()
        if name not in ("linear", "temporal"):
            raise ValueError(f"Unsupported head {name}")
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.input = nn.Linear(width, channels) if name == "temporal" else nn.Identity()
        self.layers = nn.ModuleList(
            LeftContext(channels, d) for d in ((1, 2, 3) if name == "temporal" else ())
        )
        self.history = sum(layer.pad for layer in self.layers)
        self.output = nn.Linear(channels if name == "temporal" else width, 2)

    def forward(self, hidden, valid=None):
        x = self.input((hidden - self.center) / self.scale)
        for layer in self.layers:
            x = layer(x, valid)
        return self.output(x)


@torch.inference_mode()
def blocked_encode(model, frames, *, step=32, prior=16, batch=32):
    if (
        step <= 0
        or not 0 <= prior <= step
        or batch < 1
        or frames.ndim != 2
        or not len(frames)
        or len(frames) % 4
    ):
        raise ValueError("Expected complete nonempty ticks and valid context sizes")
    hidden = model.encode(frames[None, : step * 4])[0][0]
    total = len(frames) // 4
    if total <= step:
        return hidden
    frames = F.pad(frames[4 * (step - prior) :], (0, 0, 0, 4 * (-total % step)))
    windows = frames.unfold(0, (step + prior) * 4, step * 4).transpose(1, 2)
    blocks = [hidden]
    for block in windows.split(batch):
        states = model.encode(block.contiguous())[0]
        blocks.append(states[:, prior:].flatten(0, 1))
    return torch.cat(blocks)[:total]


@dataclass(frozen=True, slots=True)
class CueTick:
    start_ms: int
    end_ms: int
    available_ms: int
    probabilities: tuple[float, float]


class StreamCues:
    step = 32
    prior = 16

    def __init__(self, model, head: CueHead, *, lag=2):
        if type(lag) is not int or lag < 0:
            raise ValueError("Invalid emission delay")
        self.model = model.eval() if hasattr(model, "eval") else model
        self.width = model.cfg.features if hasattr(model, "cfg") else model.input_size
        self.head = head.eval()
        self.lag = lag
        self.state = None
        self.frames = None
        self.hidden = None
        self.seen = 0

    @property
    def kept_ticks(self):
        length = 0 if self.frames is None else self.frames.size(1) // 4
        return length + (0 if self.hidden is None else self.hidden.size(1))

    def _step(self, x):
        length = x.size(1) // 4
        if self.seen and self.seen % self.step == 0:
            _, self.state = self.model.encode(self.frames)
        hidden, self.state = self.model.encode(x, self.state)
        frames = x if self.frames is None else torch.cat((self.frames, x), 1)
        self.frames = frames[:, -4 * self.prior :].clone()
        if self.hidden is not None:
            hidden = torch.cat((self.hidden, hidden), 1)
        if self.head.history:
            self.hidden = hidden[:, -self.head.history :].clone()
        return self.head(hidden[:, -self.head.history - length :])[
            0, -length:
        ].sigmoid()

    @torch.inference_mode()
    def push(self, frames):
        if (
            frames.ndim != 2
            or frames.size(1) != self.width
            or not len(frames)
            or len(frames) % 4
            or frames.dtype != torch.float32
            or not torch.isfinite(frames).all()
        ):
            raise ValueError("Expected whole finite float32 ticks")
        result = []
        while len(frames):
            n = 4 * (self.step - self.seen % self.step)
            current, frames = frames[:n], frames[n:]
            for p in self._step(current[None]).tolist():
                target = self.seen - self.lag
                self.seen += 1
                if target >= 0:
                    result.append(
                        CueTick(
                            target * 80, (target + 1) * 80, self.seen * 80, tuple(p)
                        )
                    )
        return result
