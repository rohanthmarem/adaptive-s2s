import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

WINDOWS = ((0, 3), (3, 8), (8, 16), (16, 32))
HISTORY_TICKS = 100


def shift_features(x: Tensor, lengths: Tensor) -> Tensor:
    distance = lengths[:, None] - torch.arange(x.size(1), device=x.device)
    parts = []
    for start, stop in WINDOWS:
        mask = ((distance > start) & (distance <= stop))[:, :, None]
        parts.append((x * mask).sum(1) / mask.sum(1).clamp_min(1))
    return torch.cat(parts, dim=-1)


def fingerprint(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class SpeakerChange:
    def __init__(self, coefficients: dict, width: int):
        self.weight = torch.as_tensor(coefficients["weight"], dtype=torch.float32)
        self.bias = float(coefficients["bias"])
        if self.weight.shape != (len(WINDOWS) * width,) or not self.weight.isfinite().all() or not math.isfinite(self.bias):
            raise ValueError("Invalid speaker-change projection")

    @classmethod
    def bind(cls, probe: dict, source: Path, graph: Path, width: int) -> dict:
        if probe["encoder"] != fingerprint(source):
            raise ValueError("Speaker-change probe was trained with a different checkpoint")
        head = cls(probe["coefficients"], width)
        return {**probe, "graph": fingerprint(graph), "coefficients": {"weight": head.weight, "bias": head.bias}}

    @classmethod
    def load(cls, bound: dict, graph: Path, width: int):
        if bound["graph"] != fingerprint(graph):
            raise ValueError("Speaker-change probe does not match the exported graph")
        return cls(bound["coefficients"], width)

    @torch.inference_mode()
    def probability(self, segments: Sequence[Tensor]) -> float | None:
        n = sum(x.size(1) for x in segments)
        if not 0 < n <= HISTORY_TICKS:
            return None
        x = torch.cat(tuple(segments), dim=1)[:, -WINDOWS[-1][1]:]
        features = shift_features(x, torch.tensor([x.size(1)]))
        return float(torch.sigmoid(features[0] @ self.weight + self.bias))
