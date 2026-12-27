import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .streaming_affect import LayerState, StreamingAffect

TAPS = ("early", "middle", "last")
VIEWS = (*TAPS, "blend")


class DepthReader(nn.Module):
    def __init__(self, source: StreamingAffect, view: str | None = None):
        super().__init__()
        depth = len(source.layers)
        if source.training or depth < 3 or (view is not None and view not in VIEWS):
            raise ValueError(
                "Expected a frozen encoder with at least three layers and a known view"
            )
        self.depths = ((depth + 2) // 3, (2 * depth + 2) // 3, depth)
        self.view = view
        self.taps = {
            n: k for n, k in zip(self.depths, TAPS, strict=True) if view in (None, k, "blend")
        }
        self.register_buffer("center", source.center)
        self.register_buffer("scale", source.scale)
        self.frame = source.frame
        self.down = source.down
        self.norm = source.norm
        self.layers = source.layers[: max(self.taps)]
        self.eval()

    def forward(self, frames: Tensor, state: tuple[LayerState, ...] | None = None):
        if (
            frames.ndim != 3
            or not frames.size(1)
            or frames.size(1) % 4
            or frames.size(2) != len(self.center)
        ):
            raise ValueError("Expected whole 80 ms acoustic ticks")
        if state is not None and len(state) != len(self.layers):
            raise ValueError("Cache depth differs from the active prefix")
        data = self.frame((frames - self.center) / self.scale)
        x = self.down(data.reshape(frames.size(0), frames.size(1) // 4, -1))
        points = {}
        next_state = []
        for i, layer in enumerate(self.layers, 1):
            x, updated = layer(x, None if state is None else state[i - 1])
            next_state.append(updated)
            if i in self.taps:
                points[self.taps[i]] = self.norm(x)
        if self.view in (None, "blend"):
            mean = (points["early"] + points["middle"] + points["last"]) / 3
            points = points | {"blend": mean} if self.view is None else {"blend": mean}
        return points, tuple(next_state)


def pool_ticks(values: Tensor, ticks: Tensor) -> Tensor:
    if (
        values.ndim != 3
        or ticks.shape != (len(values),)
        or not len(ticks)
        or ticks.dtype not in (torch.int32, torch.int64)
        or int(ticks.min()) < 1
        or int(ticks.max()) > values.size(1)
    ):
        raise ValueError("Expected a positive tick count within each sequence")
    count = ticks.to(values.device).reshape(-1, 1, 1)
    invalid = torch.arange(values.size(1), device=values.device).reshape(1, -1, 1) >= count
    masked = values.float().masked_fill(invalid, 0)
    mean = masked.sum(1, keepdim=True) / count
    variance = (masked - mean).masked_fill(invalid, 0).square().sum(1, keepdim=True) / count
    pooled = torch.cat((mean, (variance + 1e-5).sqrt()), -1).squeeze(1)
    return F.layer_norm(pooled, (pooled.size(-1),))
