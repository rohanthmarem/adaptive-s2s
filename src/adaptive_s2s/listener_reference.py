from collections import deque

import numpy as np
import torch
from torch import nn


def pool(states, lengths):
    if (
        states.ndim != 2
        or states.dtype.kind != "f"
        or not np.isfinite(states).all()
        or lengths.ndim != 1
        or lengths.dtype.kind not in "iu"
        or not len(lengths)
        or lengths.min() <= 0
        or int(lengths.sum()) != len(states)
    ):
        raise ValueError("Expected one nonempty sequence per turn")
    output = np.empty((len(lengths), 2 * states.shape[1]), np.float32)
    start = 0
    for dest, n in zip(output, lengths, strict=True):
        stop = start + int(n)
        values = states[start:stop].astype(np.float32, copy=False)
        dest[: states.shape[1]] = values.mean(axis=0)
        dest[states.shape[1] :] = values.std(axis=0)
        start = stop
    return output


def reference(current, history):
    if (
        current.ndim != 2
        or current.dtype.kind != "f"
        or not np.isfinite(current).all()
        or history.ndim != 2
        or history.dtype.kind not in "iu"
        or len(history) != len(current)
        or history.shape[1] == 0
        or (history < -1).any()
        or (history >= len(current)).any()
        or (history == np.arange(len(current))[:, None]).any()
        or (np.diff((history >= 0).astype(np.int8), axis=1) > 0).any()
    ):
        raise ValueError("Malformed prior turn indices")
    total = np.zeros_like(current, dtype=np.float32)
    for previous in history.T:
        use = previous >= 0
        total[use] += current[previous[use]]
    return total / (2 + (history >= 0).sum(1, keepdims=True)).astype(np.float32)


class Session:
    def __init__(self, width, limit=8):
        if width < 1 or limit < 1:
            raise ValueError("Empty speaker history")
        self.width = width
        self.history = deque(maxlen=limit)

    def vector(self):
        if not self.history:
            return np.zeros(self.width, np.float32)
        return np.sum(self.history, axis=0, dtype=np.float32) / (len(self.history) + 2)

    def push(self, completed):
        x = np.asarray(completed, dtype=np.float32)
        if x.shape != (self.width,) or not np.isfinite(x).all():
            raise ValueError("Invalid completed turn vector")
        self.history.append(x.copy())

    def reset(self):
        self.history.clear()


class ReferenceHead(nn.Module):
    def __init__(self, width, hidden, dropout, relative):
        super().__init__()
        self.relative = relative
        self.classifier = nn.Sequential(
            nn.Linear(width * 2, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 8)
        )

    def forward(self, current, previous):
        if current.ndim != 2 or current.shape != previous.shape:
            raise ValueError("Mismatched reference turns")
        difference = current - previous if self.relative else current
        return self.classifier(torch.cat((current, difference), dim=1))


def visible(logits, codes, scale=1.0):
    if (
        logits.ndim != 2
        or logits.shape[1] != 8
        or not logits.is_floating_point()
        or codes.shape != (len(logits),)
        or codes.dtype not in (torch.int64, torch.int32, torch.uint8)
        or ((codes < 6) | (codes > 8)).any()
        or not 0 < scale <= 10
    ):
        raise ValueError("Unknown label vocabulary or scale")
    z = logits * scale
    neutral = torch.logaddexp(z[:, 4], z[:, 6])
    merged = z.clone()
    merged[:, 4] = torch.where(codes == 7, neutral, z[:, 4])
    mask = torch.zeros_like(z, dtype=torch.bool)
    mask[:, 6] = codes != 8
    mask[:, 7] = codes == 6
    return torch.log_softmax(merged.masked_fill(mask, -torch.inf), dim=-1)
