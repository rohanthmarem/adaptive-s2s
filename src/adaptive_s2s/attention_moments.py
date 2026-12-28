import torch
from torch import nn


def check_width(width):
    if type(width) is not int or width <= 0 or width % 6:
        raise ValueError("Expected three equally sized sources and two attention groups")


def combine(first, second):
    def stack(x):
        batch, _, queries, width = x.shape
        return (
            x.transpose(1, 2).reshape(batch, queries, 2, 3, width // 3).transpose(2, 3).flatten(2)
        )

    deviation = ((second - first.square()).clamp_min(0) + 1e-5).sqrt()
    return torch.cat([stack(first), stack(deviation)], dim=-1).float()


def with_uniform(scores):
    return torch.cat((torch.zeros_like(scores[..., :1]), scores), dim=-1)


def moments(x, scores, lengths):
    if x.ndim != 3 or x.dtype != torch.float32 or not len(x):
        raise ValueError("Expected a batch of frame sequences")
    batch, time, width = x.shape
    check_width(width)
    if (
        scores.shape != (batch, time, 2, 2)
        or scores.dtype != x.dtype
        or lengths.shape != (batch,)
        or lengths.dtype != torch.int64
        or not time
        or lengths.min() < 1
        or lengths.max() > time
    ):
        raise ValueError("Unmatched frame counts and attention scores")
    valid = torch.arange(time, device=x.device)[None, :] < lengths[:, None]
    frames = x.masked_fill(~valid[:, :, None], 0)
    scores = scores.masked_fill(~valid[:, :, None, None], 0)
    if not torch.isfinite(frames).all() or not torch.isfinite(scores).all():
        raise ValueError("Expected finite observations")
    logits = with_uniform(scores).masked_fill(~valid[:, :, None, None], -torch.inf)
    weights = logits.permute(0, 2, 3, 1).double().softmax(-1)
    ordered = frames.reshape(batch, time, 3, 2, -1).permute(0, 3, 1, 2, 4).flatten(3).double()
    return combine(weights @ ordered, weights @ ordered.square())


class OnlineMoments:
    def __init__(self, width):
        check_width(width)
        self.width = width
        self.reset()

    def reset(self):
        self.count = 0
        self.maximum = torch.full((2, 3, 1), -torch.inf, dtype=torch.float64)
        self.mass = torch.zeros_like(self.maximum)
        self.first = torch.zeros(2, 3, self.width // 2, dtype=torch.float64)
        self.second = torch.zeros_like(self.first)

    @property
    def elements(self):
        return sum(x.numel() for x in (self.maximum, self.mass, self.first, self.second))

    @torch.no_grad()
    def update(self, frame, scores):
        if (
            frame.shape != (self.width,)
            or scores.shape != (2, 2)
            or any(
                v.device.type != "cpu" or v.dtype != torch.float32 or not torch.isfinite(v).all()
                for v in (frame, scores)
            )
        ):
            raise ValueError("Invalid streaming observation")
        x = frame.double().reshape(3, 2, -1).transpose(0, 1).reshape(2, 1, -1)
        logits = with_uniform(scores).double().unsqueeze(-1)
        peak = torch.maximum(self.maximum, logits)
        retained = (self.maximum - peak).exp()
        weight = (logits - peak).exp()
        self.mass.mul_(retained).add_(weight)
        self.first.mul_(retained).addcmul_(weight, x)
        self.second.mul_(retained).addcmul_(weight, x.square())
        self.maximum = peak
        self.count += 1

    def read(self):
        if not self.count:
            raise ValueError("No completed ticks")
        return combine((self.first / self.mass)[None], (self.second / self.mass)[None])[0]


class FrameAttention(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        check_width(width)
        if mode not in ("learned", "uniform", "random"):
            raise ValueError("Unknown attention treatment")
        self.width = width
        self.mode = mode
        self.scorer = nn.Sequential(nn.Linear(width, 48), nn.Tanh(), nn.Linear(48, 4))
        for layer in (self.scorer[0], self.scorer[-1]):
            nn.init.zeros_(layer.bias)
        self.scorer.requires_grad_(mode == "learned")
        self.joint = nn.Sequential(
            nn.Linear(8 * width, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, 8),
        )
        self.skip = nn.Linear(4 * width, 8)
        self.register_buffer("center", torch.zeros(width * 2))
        self.register_buffer("scale", torch.ones(width * 2))

    @torch.no_grad()
    def set_statistics(self, center, scale):
        if (
            any(
                v.shape != self.scale.shape
                or v.dtype != self.scale.dtype
                or not torch.isfinite(v).all()
                for v in (center, scale)
            )
            or scale.min() < 1e-5
        ):
            raise ValueError("Expected finite training statistics")
        self.center.copy_(center)
        self.scale.copy_(scale)

    def scores(self, x):
        if self.mode == "uniform":
            return x.new_zeros((*x.shape[:-1], 2, 2))
        return 4 * self.scorer(x).tanh().unflatten(-1, (2, 2))

    def summarize(self, x, lengths):
        if x.ndim != 3 or x.size(-1) != self.width:
            raise ValueError("Expected the trained acoustic width")
        valid = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        ticks = x.masked_fill(~valid.unsqueeze(-1), 0)
        return moments(ticks, self.scores(ticks), lengths)

    def decide(self, summary, past):
        if (
            summary.shape != (len(past), 3, 2 * self.width)
            or past.shape != (len(summary), self.width * 2)
            or past.dtype != summary.dtype
            or not torch.isfinite(past).all()
        ):
            raise ValueError("Unmatched prior speech")
        z = (summary - self.center) / self.scale
        relative = z - past[:, None, :]
        merged = torch.cat((z[:, 0], relative.flatten(1)), 1)
        return self.joint(merged) + self.skip(merged[:, : 4 * self.width])

    def forward(self, x, lengths, past):
        return self.decide(self.summarize(x, lengths), past)

    def stream(self):
        if self.training or self.center.device.type != "cpu":
            raise ValueError("Streaming requires a CPU evaluation model")
        return AttentionSession(self)


class AttentionSession:
    def __init__(self, model):
        self.model = model
        self.pool = OnlineMoments(model.width)

    def reset(self):
        self.pool.reset()

    @property
    def count(self):
        return self.pool.count

    def summary(self):
        return self.pool.read()[None]

    @torch.inference_mode()
    def push(self, frame, past):
        if (
            self.model.training
            or past.shape != (1, 2 * self.model.width)
            or past.dtype != torch.float32
            or past.device.type != "cpu"
            or not torch.isfinite(past).all()
            or frame.shape != (self.model.width,)
            or frame.dtype != torch.float32
            or frame.device.type != "cpu"
        ):
            raise ValueError("Invalid live features or speaker state")
        self.pool.update(frame, self.model.scores(frame))
        return self.model.decide(self.summary(), past)
