import torch
from torch import nn
from torch.nn import functional as F


class Transition(nn.Module):
    labels = ("neutral", "angry", "happy", "sad")
    history = 11

    def __init__(self, width: int):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU())
        self.output = nn.Sequential(
            nn.Linear(192, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, len(self.labels)),
        )

    @staticmethod
    def _recent(prefix: torch.Tensor, width: int) -> torch.Tensor:
        ticks = torch.arange(1, prefix.size(1), device=prefix.device)
        left = (ticks - width).clamp_min(0)
        return (prefix[:, 1:] - prefix.index_select(1, left)) / (ticks - left).view(
            1, -1, 1
        )

    def step(self, x: torch.Tensor, state: torch.Tensor | None = None):
        if x.ndim != 3 or x.size(1) < 1:
            raise ValueError("Expected complete batches of ticks")
        current = self.project(x)
        if state is not None:
            if (
                state.ndim != 3
                or state.size(0) != x.size(0)
                or state.size(1) > self.history
                or state.size(2) != current.size(2)
            ):
                raise ValueError("Incompatible transition history")
            joined = torch.cat((state, current), dim=1)
        else:
            joined = current
        prefix = F.pad(joined.cumsum(1), (0, 0, 1, 0))
        short = self._recent(prefix, 4)[:, -x.size(1) :]
        long = self._recent(prefix, self.history + 1)[:, -x.size(1) :]
        return self.output(torch.cat((current, short, long), dim=-1)), joined[
            :, -self.history :
        ].clone()

    def forward(self, x: torch.Tensor):
        return self.step(x)[0]
