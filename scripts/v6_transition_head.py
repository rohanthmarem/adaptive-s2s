from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s.transition_head import Transition
from scripts import v6_transition_features as ft


@dataclass(frozen=True)
class Examples:
    x: list[torch.Tensor]
    y: list[torch.Tensor]

    def __post_init__(self):
        if not self.x or len(self.x) != len(self.y):
            raise ValueError("Mismatched recordings")
        for h, ref in zip(self.x, self.y, strict=True):
            if (
                h.ndim != 2
                or not len(h)
                or h.shape[1] != self.x[0].shape[1]
                or ref.shape != (len(h), 4)
                or not torch.isfinite(h).all()
                or not torch.isfinite(ref).all()
                or (ref < 0).any()
                or (ref.sum(1) <= 0).any()
            ):
                raise ValueError("Invalid transition panel")

    def stats(self):
        width = self.x[0].size(-1)
        sums = torch.zeros(width, dtype=torch.float64)
        sums2 = torch.zeros_like(sums)
        frames = 0
        for block in self.x:
            h = block.float()
            sums += h.sum(0, dtype=torch.float64)
            sums2 += h.square().sum(0, dtype=torch.float64)
            frames += len(h)
        mean = sums / frames
        scale = (sums2 / frames - mean.square()).clamp_min(0.05**2).sqrt()
        return mean.float(), scale.float()


def read(arm, split, items):
    x, y = [], []
    for offset in range(0, len(items), 24):
        source = ft.ROOT / split / f"{offset:05}.npz"
        _, ref, n = ft.load_block(
            source,
            ft.digest(ft.data.RECIPE),
            split,
            offset,
            len(items[offset : offset + 24]),
        )
        h = ft.read_cache(ft.features(arm, split, offset), ft.identity(arm, source), n)
        x.extend(torch.from_numpy(h).split(n.tolist()))
        y.extend(torch.from_numpy(ref).split(n.tolist()))
    return Examples(x, y)


def balance(items, errors):
    grouped = defaultdict(lambda: defaultdict(list))
    for row, score in zip(items, errors, strict=True):
        if not np.isfinite(score) or not -1e-12 <= score <= 1.0 + 1e-12:
            raise ValueError("Invalid error rate")
        grouped[row["corpus"]][row["speaker"]].append(float(np.clip(score, 0, 1)))
    if not grouped:
        raise ValueError("Missing actors")
    return float(
        np.mean(
            [
                np.mean([np.mean(e) for e in speakers.values()])
                for speakers in grouped.values()
            ]
        )
    )


def loss(logits, ref):
    durations = ref.sum((1, 2))
    if (durations <= 0).any():
        raise ValueError("Every sequence requires supervision")
    return -((logits.log_softmax(-1) * ref).sum((1, 2)) / durations).mean()


def normalize(batch, center, scale):
    return ((pad_sequence(batch, batch_first=True).float() - center) / scale).clamp(
        -8, 8
    )


def fit(panel, seed, *, epochs=12, batch=36):
    center, scale = panel.stats()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Transition(len(center))
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.002, weight_decay=0.025, foreach=False
        )
        rng = torch.Generator().manual_seed(seed)
        losses = []
        for epoch in range(epochs):
            total = 0.0
            opt.param_groups[0]["lr"] = 0.002 * (1 - 0.85 * epoch / epochs)
            for selection in torch.randperm(len(panel.x), generator=rng).split(batch):
                ids = selection.tolist()
                x = normalize([panel.x[i] for i in ids], center, scale)
                y = pad_sequence([panel.y[i] for i in ids], batch_first=True).float()
                error = loss(model(x), y)
                opt.zero_grad(set_to_none=True)
                error.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += error.item() * len(ids)
            losses.append(total / len(panel.x))
    return {
        "center": center,
        "scale": scale,
        "seed": seed,
        "state": model.state_dict(),
        "loss": losses,
    }


@torch.inference_mode()
def probabilities(heads, inputs):
    if not heads or not inputs:
        raise ValueError("Expected trained heads and recordings")
    result = [np.zeros((len(h), 4)) for h in inputs]
    for head in heads:
        center, scale = head["center"], head["scale"]
        if (
            center.ndim != 1
            or center.shape != scale.shape
            or not torch.isfinite(center + scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Unusable transition calibration")
        model = Transition(len(center)).eval()
        model.load_state_dict(head["state"])
        for offset in range(0, len(inputs), 24):
            batch = inputs[offset : offset + 24]
            x = normalize(batch, center, scale)
            scores = model(x).softmax(-1).numpy()
            for i, h in enumerate(batch):
                result[offset + i] += scores[i, : len(h)] / len(heads)
    return result
