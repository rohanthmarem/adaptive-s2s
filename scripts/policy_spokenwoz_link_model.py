from __future__ import annotations

import hashlib
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_link_audit as audit


FIT = audit.SPEC["fit"]
ARMS = tuple(FIT["arms"])
POLICIES = (*ARMS, "wrong_links", "exact_link", "chance")
WIDTH = audit.SPEC["reader"]["width"]
RUN = data.SPEC["predict"]["limits"]["max_run"]
MASK = -1.0e4


def keys(cell):
    return tuple(q for q, _ in cell.memory)


def wrong(cell):
    current = keys(cell)
    if len(current) == 3:
        return None, current[2], current[1]
    return current[::-1]


def exact(cell):
    matches = [i for i, (q, _) in enumerate(cell.memory) if q == cell.query]
    return matches[0] if len(matches) == 1 else None


def shuffled_keys(cells):
    rows = [list(keys(cell)) for cell in cells]
    positions = [(i, j) for i, row in enumerate(rows) for j in range(1, len(row))]
    if len(positions) < 2:
        raise ValueError("Insufficient answered turns for key control")
    random.Random(FIT["shuffle_seed"]).shuffle(positions)
    values = [rows[i][j] for i, j in positions]
    for (i, j), value in zip(positions, values[1:] + values[:1], strict=True):
        rows[i][j] = value
    return tuple(map(tuple, rows))


def batch(cells, vectors, key_rows=None):
    if not cells:
        raise ValueError("Empty batch")
    if key_rows is None:
        key_rows = [keys(c) for c in cells]
    n = len(cells)
    k = max(len(cell.memory) for cell in cells)
    length = max(len(vectors[text]) for cell in cells for _, text in cell.memory)
    source = np.zeros((n, k, length, 384), dtype=np.float32)
    query = np.zeros((n, 384), dtype=np.float32)
    issued = np.zeros((n, k, 384), dtype=np.float32)
    widths = np.zeros((n, k), dtype=np.int64)
    present = np.zeros((n, k), dtype=bool)
    for i, (cell, row) in enumerate(zip(cells, key_rows, strict=True)):
        query[i] = vectors[cell.query].mean(axis=0, dtype=np.float32)
        for j, ((_, text), q) in enumerate(zip(cell.memory, row, strict=True)):
            words = vectors[text]
            if words.ndim != 2 or words.shape[1] != 384 or not len(words):
                raise ValueError("Invalid reply matrix")
            widths[i, j] = len(words)
            source[i, j, :len(words)] = words
            if q is not None:
                issued[i, j] = vectors[q].mean(axis=0, dtype=np.float32)
                present[i, j] = True
    return tuple(map(torch.from_numpy, (source, query, issued, widths, present)))


def spans(parts, widths, bias):
    start, end, inside = parts.unbind(-1)
    n = start.shape[-1]
    left = torch.arange(n)[:, None]
    lengths = torch.arange(1, RUN + 1)[None, :]
    right = left + lengths
    safe = right.clamp(max=n)
    prefix = F.pad(inside.cumsum(-1), (1, 0))
    mean = (prefix[..., safe] - prefix[..., :-1, None]) / lengths
    scores = start[..., None] + end[..., safe - 1] + mean + bias
    return scores.masked_fill(right > widths[..., None, None], MASK).flatten(-2)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(384, WIDTH)
        self.link = nn.Sequential(nn.Linear(7 * WIDTH + 1, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))
        self.extract = nn.Sequential(nn.Linear(5 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 3))
        self.length = nn.Parameter(torch.zeros(RUN))

    def forward(self, source, query, issued, widths, present):
        query = query[:, None, :].expand_as(issued)
        cosine = F.cosine_similarity(query, issued, dim=-1)[..., None]
        q = torch.tanh(self.project(query))
        k = torch.tanh(self.project(issued)) * present[..., None]
        token = torch.tanh(self.project(source))
        visible = torch.arange(token.shape[2]) < widths[..., None]
        pooled = (token * visible[..., None]).sum(2) / widths.clamp_min(1)[..., None]
        fields = (pooled, q, k, q * k, (q - k).abs(), pooled * q, pooled * k, cosine)
        logits = self.link(torch.cat(fields, -1)).squeeze(-1).masked_fill(widths == 0, MASK)
        q = q.unsqueeze(2).expand_as(token)
        k = k.unsqueeze(2).expand_as(token)
        local = self.extract(torch.cat((token, q, k, token * q, token * k), -1))
        return logits, spans(local, widths, self.length)


def initialize():
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(FIT["initialization"])
    net = Reader().cpu()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=FIT["learning_rate"], weight_decay=FIT["weight_decay"], foreach=False,
    )
    return net, optimizer


def update(net, optimizer, cells, vectors, targets, key_rows=None):
    inputs = batch(cells, vectors, key_rows)
    widths = inputs[3].tolist()
    turns, offsets = [], []
    for (source, start, size), lengths in zip(targets, widths, strict=True):
        if source == 0 and start == size == 0:
            offsets.append(-100)
        elif 1 <= source <= len(lengths) and 1 <= size <= RUN and 0 <= start <= lengths[source - 1] - size:
            offsets.append(start * RUN + size - 1)
        else:
            raise ValueError("Training target outside caller reply")
        turns.append(source)
    net.train()
    optimizer.zero_grad(set_to_none=True)
    logits, paths = net(*inputs)
    labels = torch.tensor(turns, dtype=torch.long)
    loss = F.cross_entropy(F.pad(logits, (1, 0)), labels, reduction="sum")
    selected = paths[torch.arange(len(cells)), (labels - 1).clamp_min(0)]
    loss = (loss + F.cross_entropy(selected, torch.tensor(offsets), reduction="sum")) / len(cells)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite reader loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), FIT["gradient_clip"], error_if_nonfinite=True, foreach=False)
    optimizer.step()
    return float(loss.detach())


def checkpoint(net, optimizer, step):
    blocks = [data.canonical({"updates": step})]
    for param in net.parameters():
        state = optimizer.state[param]
        if state["step"].item() != step:
            raise ValueError("Optimizer step mismatch")
        for tensor in (param, state["exp_avg"], state["exp_avg_sq"]):
            values = tensor.detach().cpu().numpy()
            if values.dtype != np.dtype("<f4") or not np.isfinite(values).all():
                raise ValueError("Invalid optimizer arrays")
            blocks.append(values.tobytes())
    return b"".join(blocks)


def restore(payload, step):
    header = data.canonical({"updates": step})
    if type(step) is not int or step < 1 or not payload.startswith(header):
        raise ValueError("Invalid checkpoint header")
    net, opt = initialize()
    raw = np.frombuffer(payload, dtype="<f4", offset=len(header))
    if len(raw) != 3 * sum(p.numel() for p in net.parameters()) or not np.isfinite(raw).all():
        raise ValueError("Invalid checkpoint length or values")
    position = 0
    with torch.no_grad():
        for param in net.parameters():
            count = param.numel()
            arrays = [
                torch.from_numpy(raw[position + j * count:position + (j + 1) * count].copy()).view_as(param)
                for j in range(3)
            ]
            position += count * 3
            param.copy_(arrays[0])
            opt.state[param] = {
                "step": torch.tensor(float(step), dtype=torch.float32),
                "exp_avg": arrays[1], "exp_avg_sq": arrays[2],
            }
    return net, opt


def decode(logits, scores, widths, only=None):
    logits = np.asarray(logits)[:len(widths)]
    scores = np.asarray(scores)[:len(widths)]
    if not np.isfinite(logits).all() or not np.isfinite(scores).all() or not len(widths):
        raise ValueError("Nonfinite or empty reader decision")
    if only is None:
        indices = np.flatnonzero(logits == logits.max())
        if len(indices) != 1:
            return ()
        index = int(indices[0])
    else:
        index = only
    if logits[index] <= 0:
        return ()
    row = scores[index]
    winners = np.flatnonzero(row == row.max())
    if len(winners) != 1:
        return ()
    start, size = divmod(int(winners[0]), RUN)
    if start + size >= widths[index]:
        raise ValueError("Selected padding")
    left = sum(widths[:index]) + start
    return tuple(range(left, left + size + 1))


def chance(cell, widths, prior):
    if not 0 <= prior <= 1:
        raise ValueError("Invalid training NULL prevalence")
    rng = random.Random("91031:" + cell.key())
    if rng.random() < prior:
        return ()
    index = rng.randrange(len(widths))
    start, size = rng.choice([
        (i, k) for i in range(widths[index]) for k in range(1, min(RUN, widths[index] - i) + 1)
    ])
    left = sum(widths[:index]) + start
    return tuple(range(left, left + size))


@torch.inference_mode()
def forecast(models, cells, vectors, prior):
    if set(models) != set(ARMS):
        raise ValueError("Unregistered model set")
    results = [{} for _ in cells]
    traces = [hashlib.sha256() for _ in cells]
    for name in (*ARMS, "wrong_links"):
        rows = None
        if name == "no_keys":
            rows = [(None,) * len(cell.memory) for cell in cells]
        if name == "wrong_links":
            rows = [wrong(cell) for cell in cells]
        inputs = batch(cells, vectors, rows)
        net = models["linked" if name == "wrong_links" else name]
        logits, scores = (x.numpy() for x in net.eval()(*inputs))
        for i, cell in enumerate(cells):
            widths = inputs[3][i, :len(cell.memory)].tolist()
            results[i][name] = list(decode(logits[i], scores[i], widths))
            traces[i].update(logits[i].tobytes())
            traces[i].update(scores[i].tobytes())
            if name == "linked":
                key = exact(cell)
                results[i]["exact_link"] = [] if key is None else list(decode(logits[i], scores[i], widths, key))
                results[i]["chance"] = list(chance(cell, widths, prior))
    return [
        {"status": "ok", "paths": choices, "trace": h.hexdigest()}
        for choices, h in zip(results, traces, strict=True)
    ]
