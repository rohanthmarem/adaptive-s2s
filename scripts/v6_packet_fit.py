import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.v6_packet_methods import LEARNED, PLAN

SETUP = PLAN["fit"]


class Router(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.key = nn.Linear(width, SETUP["projection"])
        self.query = copy.deepcopy(self.key)
        self.bias = nn.Parameter(torch.tensor([-math.log(3), -math.log(2), 0.0]))

    def compare(self, past, present):
        similarity = F.cosine_similarity(self.key(past), self.query(present), dim=-1)
        return 4 * (1 - similarity) - 2

    def forward(self, windows):
        return self.compare(windows[:, :3], windows[:, 1:]) + self.bias

    @torch.inference_mode()
    def decisions(self, features):
        hits = np.zeros(len(features), dtype=np.bool_)
        if len(features) >= 3:
            slot = torch.arange(len(features) - 2) % 4
            used = slot < 3
            score = self.compare(features[1:-1][used], features[2:][used])
            values = score + self.bias[slot[used]]
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite boundary decision")
            hits[2:][used.numpy()] = (values >= 0).numpy()
        return hits


def distribution(logits):
    hit = logits.sigmoid()
    survival = F.pad((1 - hit).cumprod(-1), (1, 0), value=1)
    return F.pad(hit, (0, 1), value=1) * survival


def expected(left, right, cost):
    mix = distribution(left).unsqueeze(-1) * distribution(right).unsqueeze(-2)
    return (mix * cost).sum((-1, -2)).mean()


def window_cost(features):
    pairs = (len(features) - 2) // 4 - 1
    if pairs < 1 or features.ndim != 2:
        raise ValueError("Need two full cut windows")
    segments = features[2:].unfold(0, 7, 4)[:pairs].transpose(1, 2).double()
    gram = torch.bmm(segments, segments.transpose(1, 2)) / features.shape[1]
    prefix = F.pad(gram.cumsum(1).cumsum(2), (1, 0, 1, 0))
    norm = F.pad(gram.diagonal(dim1=1, dim2=2).cumsum(1), (1, 0))
    start = torch.arange(4)[:, None]
    stop = torch.arange(4, 8)[None, :]
    magnitude = norm[:, stop] - norm[:, start]
    squared_sum = prefix[:, stop, stop] + prefix[:, start, start] - 2 * prefix[:, start, stop]
    residual = magnitude - squared_sum / (stop - start)
    return (residual.clamp_min(0) / 4).float()


def normalize(head, hidden):
    return (torch.from_numpy(hidden).float() - head.center) / head.scale


def normalized_router(head, router):
    return lambda x: router.decisions(normalize(head, x))


def objectives(train, head):
    moments = np.zeros((2, 2), dtype=np.float64)
    ticks = 0
    pending = {}
    for row in train:
        if row.name in pending:
            raise ValueError(f"Repeated training recording {row.name}")
        p = row.probabilities.astype(np.float64)
        moments[0] += p.sum(0)
        moments[1] += np.square(p).sum(0)
        ticks += len(p)
        pending[row.name] = (
            window_cost(normalize(head, row.hidden)),
            torch.from_numpy(p),
        )
    if not ticks:
        raise ValueError("Missing training recordings")
    center = moments[0] / ticks
    variance = moments[1] / ticks - center**2
    scale = np.sqrt(np.maximum(variance, SETUP["epsilon"]))
    costs = {}
    for name, (hidden, scores) in pending.items():
        cue = window_cost((scores - torch.from_numpy(center)) / torch.from_numpy(scale))
        costs[name] = {
            "acoustic": hidden,
            "learned": SETUP["weight_cue"] * cue + SETUP["weight_hidden"] * hidden,
        }
    return costs, {"ticks": ticks, "mean": center.tolist(), "scale": scale.tolist()}


def epoch_step(router, optimizer, hidden, cost, batch, rng):
    windows = hidden[1 : 1 + 4 * (len(cost) + 1)].reshape(-1, 4, hidden.shape[1])
    if len(windows) != (len(hidden) - 2) // 4:
        raise ValueError("Training data and cut windows disagree")
    value = 0.0
    indices = torch.randperm(len(cost), generator=rng)
    for chosen in indices.split(batch):
        optimizer.zero_grad(set_to_none=True)
        logits = router(windows[torch.cat((chosen, chosen + 1))])
        left, right = logits.chunk(2)
        loss = expected(left, right, cost[chosen])
        loss.backward()
        nn.utils.clip_grad_norm_(router.parameters(), SETUP["clipping"], error_if_nonfinite=True)
        optimizer.step()
        value += len(chosen) * loss.item()
    if not math.isfinite(value):
        raise ValueError("Invalid training loss")
    return value


def train_router(head, method, train, cost, evaluate):
    if method not in LEARNED or sorted(train) != sorted(cost):
        raise ValueError("Expected complete training costs for a learned router")
    torch.manual_seed(SETUP["seed"])
    rng = torch.Generator().manual_seed(SETUP["seed"])
    names = sorted(train)
    router = Router(len(head.center))
    optimizer = torch.optim.AdamW(
        router.parameters(), lr=SETUP["lr"], weight_decay=SETUP["weight_decay"]
    )
    history = []
    best = None
    total = sum(len(cost[name][method]) for name in names)
    for epoch in range(SETUP["epochs"]):
        aggregate = 0
        router.train()
        for index in torch.randperm(len(names), generator=rng).tolist():
            name = names[index]
            aggregate += epoch_step(
                router, optimizer, normalize(head, train[name]), cost[name][method], SETUP["batch"], rng
            )
        result = evaluate(normalized_router(head, router.eval()))
        current = {"epoch": epoch + 1, "distortion": aggregate / total, "validation": result}
        print(method, epoch + 1, round(current["distortion"], 5), round(result["macro"], 5), flush=True)
        if best is None or result["macro"] > best[0]["validation"]["macro"]:
            best = (current, copy.deepcopy(router.state_dict()))
        history.append(current)
    return {
        "pairs": total,
        "parameters": sum(p.numel() for p in router.parameters()),
        "curve": history,
        "epoch": best[0]["epoch"],
    }, best[1]
