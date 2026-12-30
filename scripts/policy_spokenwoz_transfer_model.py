from __future__ import annotations

import math
import random
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_link_audit as audit
from scripts import policy_spokenwoz_link_model as p91
from scripts import policy_spokenwoz_link_steps as steps
from scripts import policy_spokenwoz_transfer_data as study


PARAM = study.ROUTE
BATCH = PARAM["batch"]
UPDATES = study.CONFIG["fit_chunk"]
WIDTH = PARAM["width"]


def frequencies(questions):
    texts = set(questions)
    counts = Counter()
    for text in texts:
        counts.update(set(data.words(text)))
    return {"n": len(texts), "df": dict(counts)}


class Space:
    def __init__(self, vectors, counts):
        self.vectors = vectors
        self.counts = counts

    def weight(self, token):
        return 1 + math.log((1 + self.counts["n"]) / (1 + self.counts["df"].get(token, 0)))

    @lru_cache(maxsize=16384)
    def pooled(self, text, weighted=False):
        values = self.vectors[text]
        if not weighted:
            return values.mean(0, dtype=np.float32)
        scale = np.array([self.weight(t) for t in data.words(text)], dtype=np.float32)
        return np.average(values.astype(np.float32), axis=0, weights=scale)


def similarity(a, b):
    product = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b)) / max(1e-12, product)


def similarities(cell, space):
    result = {name: [] for name in PARAM["retrieval"]}
    question = set(data.words(cell.query))
    for issued, _ in cell.memory[1:]:
        for name, weighted in (("cosine", False), ("idf_cosine", True)):
            result[name].append(similarity(space.pooled(cell.query, weighted), space.pooled(issued, weighted)))
        written = set(data.words(issued))
        joint = math.fsum(space.weight(t) for t in sorted(written & question))
        either = math.fsum(space.weight(t) for t in sorted(written | question))
        result["idf_jaccard"].append(joint / either)
    return result


def exact(cell):
    matches = [
        j for j, (q, _) in enumerate(cell.memory[1:], 1) if study.lexical(q) == study.lexical(cell.query)
    ]
    return matches[0] if len(matches) == 1 else 0


def best(values):
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite retrieval score")
    if not len(values):
        return 0, 0.0
    maximum = max(values)
    matches = [i for i, value in enumerate(values, 1) if value == maximum]
    return (matches[0] if len(matches) == 1 else 0), float(maximum)


def choose(values, threshold):
    index, score = best(values)
    if not math.isfinite(threshold):
        raise ValueError("Nonfinite threshold")
    return index if score > threshold else 0


def calibrate(scores, truth):
    positives = sum(t != 0 for t in truth)
    negatives = len(truth) - positives
    if not positives or not negatives:
        raise ValueError("Both classes are required in the training calibration partition")
    change = Counter()
    correct = 0
    for values, target in zip(scores, truth, strict=True):
        if not values or not 0 <= target <= len(values):
            raise ValueError("Invalid calibration row")
        index, score = best(values)
        weight = positives if target == 0 else negatives
        correct += (index == target) * weight
        change[score] += ((target == 0) - (target == index)) * weight
    winner = correct, math.nextafter(min(change), -math.inf)
    for score in sorted(change):
        correct += change[score]
        winner = max(winner, (correct, score))
    return winner[1]


def batch(cells, space, mode="linked"):
    n = len(cells)
    count = max(1, max(len(c.memory) - 1 for c in cells))
    query = np.zeros((n, 384), np.float32)
    keys = np.zeros((n, count, 384), np.float32)
    replies = np.zeros_like(keys)
    valid = np.zeros((n, count), bool)
    for j, cell in enumerate(cells):
        query[j] = space.pooled(cell.query)
        pairs = cell.memory[1:]
        for i, (_, reply) in enumerate(pairs):
            valid[j, i] = True
            if mode != "no_keys":
                key = pairs[-1 - i if mode == "wrong_links" else i][0]
                keys[j, i] = space.pooled(key)
            replies[j, i] = space.pooled(reply)
    return tuple(map(torch.from_numpy, (query, keys, replies, valid)))


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(384, WIDTH)
        self.match = nn.Sequential(nn.Linear(7 * WIDTH + 1, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))

    def forward(self, query, keys, replies, valid):
        query = query[:, None, :].expand_as(keys)
        cosine = F.cosine_similarity(query, keys, dim=-1)[..., None]
        q = torch.tanh(self.project(query))
        k = torch.tanh(self.project(keys)) * keys.ne(0).any(-1, keepdim=True)
        reply = torch.tanh(self.project(replies))
        features = (q, k, reply, q * k, (q - k).abs(), reply * q, reply * k, cosine)
        output = self.match(torch.cat(features, dim=-1)).squeeze(-1)
        return output.masked_fill(~valid, -1e4)


def initialize():
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(PARAM["seed"])
    model = Router().cpu()
    opt = torch.optim.AdamW(model.parameters(), lr=PARAM["lr"], weight_decay=PARAM["decay"], foreach=False)
    return model, opt


def update(model, opt, cells, truth, space, arm):
    if any(not 0 <= target < len(c.memory) for c, target in zip(cells, truth, strict=True)):
        raise ValueError("Training route exceeds completed pairs")
    model.train()
    opt.zero_grad(set_to_none=True)
    values = model(*batch(cells, space, arm))
    loss = F.cross_entropy(F.pad(values, (1, 0)), torch.tensor(truth, dtype=torch.long))
    if not torch.isfinite(loss):
        raise ValueError("Invalid selector loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), PARAM["clip"], error_if_nonfinite=True, foreach=False)
    opt.step()


def restore(blob, step):
    header = data.canonical({"updates": step})
    if not blob.startswith(header) or type(step) is not int or step <= 0:
        raise ValueError("Changed selector checkpoint")
    net, opt = initialize()
    values = np.frombuffer(blob, dtype="<f4", offset=len(header))
    if len(values) != sum(p.numel() for p in net.parameters()) * 3 or not np.isfinite(values).all():
        raise ValueError("Invalid selector state")
    pos = 0
    with torch.no_grad():
        for p in net.parameters():
            size = p.numel()
            weights, m, v = torch.from_numpy(values[pos:pos + size * 3].copy()).reshape(3, *p.shape)
            p.copy_(weights)
            opt.state[p] = {"step": torch.tensor(float(step), dtype=torch.float32), "exp_avg": m, "exp_avg_sq": v}
            pos += 3 * size
    if p91.checkpoint(net, opt, step) != blob:
        raise ValueError("Selector checkpoint mismatch")
    return net, opt


def derangement(count):
    if count < 2:
        raise ValueError("Too few assigned rows")
    order = list(range(count))
    random.Random(PARAM["shuffle_seed"]).shuffle(order)
    result = [0] * count
    for i, j in zip(order, order[1:] + order[:1], strict=True):
        result[i] = j
    return result


@torch.inference_mode()
def score(cells, space, nets):
    if set(nets) != set(study.TRAINED):
        raise ValueError("Incomplete router comparison")
    rows = [similarities(cell, space) for cell in cells]
    for name in (*study.TRAINED, "wrong_links"):
        model = nets["linked" if name == "wrong_links" else name]
        values = model.eval()(*batch(cells, space, name)).tolist()
        for result, row, cell in zip(rows, values, cells, strict=True):
            result[name] = row[:len(cell.memory) - 1]
    return rows


def routes(cell, scores, thresholds):
    result = {k: choose(scores[k], thresholds[k]) for k in study.CALIBRATED}
    result.update(
        last=len(cell.memory) - 1, exact=exact(cell), abstain=0,
        wrong_links=choose(scores["wrong_links"], thresholds["linked"]),
    )
    return result


def supervision(ctx):
    frame = ctx.prior.result("audit")
    packet = audit.population("train", frame)
    archive = steps.sealed(ctx.prior, "embed-train", "embeddings")
    vectors = steps.Vectors(steps.Layout(packet), archive)
    sets, invalid = {}, {}
    for name in ("fit", "calibration"):
        rows = study.samples(ctx, name)
        sets[name] = [row for row in rows if all(vectors.codes[text] == "ok" for text in (*row.cell.texts(), row.native))]
        invalid[name] = len(rows) - len(sets[name])
    return sets["fit"], sets["calibration"], vectors, invalid


def train(ctx, series):
    steps.environment(ctx.environment)
    fit, calibration, vectors, invalid = supervision(ctx)
    counts = frequencies(q for row in fit for q, _ in row.cell.memory[1:])
    space = Space(vectors, counts)
    shuffle = derangement(len(fit))
    batches = steps.chunks(len(fit), BATCH)
    total = PARAM["epochs"] * batches
    groups = steps.chunks(total, UPDATES)
    count = len(study.TRAINED) * groups
    window = steps.Window(ctx)

    @lru_cache(maxsize=1)
    def order(epoch):
        ids = list(range(len(fit)))
        random.Random(PARAM["epoch_seed"] + epoch).shuffle(ids)
        return ids

    def sample(i, arm):
        row = fit[i]
        if arm == "native":
            return audit.Cell(row.cell.memory, row.native)
        if arm == "shuffled_train":
            return audit.Cell(row.cell.memory, fit[shuffle[i]].cell.query)
        return row.cell

    def expected(i):
        arm, group = divmod(i, groups)
        return {"arm": study.TRAINED[arm], "start": group * UPDATES, "stop": min(total, (group + 1) * UPDATES)}

    if len(series) > count or any(entry.meta != expected(i) for i, entry in enumerate(series.entries)):
        raise ValueError("Invalid fit prefix")
    while len(series) < count:
        if not window.proceed():
            return steps.paused(series, count, len(fit))
        meta = expected(len(series))
        net, opt = restore(series.payload(-1), meta["start"]) if meta["start"] else initialize()
        for step in range(meta["start"], meta["stop"]):
            ctx.budget.check()
            epoch, block = divmod(step, batches)
            ids = order(epoch)[block * BATCH:(block + 1) * BATCH]
            items = [sample(i, meta["arm"]) for i in ids]
            update(net, opt, items, [fit[i].target for i in ids], space, meta["arm"])
        series.append(meta, p91.checkpoint(net, opt, meta["stop"]))
        window.saved()
    if ctx.budget.remaining() < 15:
        return steps.paused(series, count, len(fit))
    choices = {k: (i + 1) * groups - 1 for i, k in enumerate(study.TRAINED)}
    nets = {k: restore(series.payload(pos), total)[0] for k, pos in choices.items()}
    scores = []
    for at in range(0, len(calibration), BATCH):
        ctx.budget.check()
        scores.extend(score([s.cell for s in calibration[at:at + BATCH]], space, nets))
    truth = [item.target for item in calibration]
    cuts = {name: calibrate([s[name] for s in scores], truth) for name in study.CALIBRATED}
    return {
        "choices": choices, "checkpoints": series.digest, "steps": total, "chunks": count,
        "idf": study.save("idf.json", data.canonical(counts)), "thresholds": cuts,
        "fit": len(fit), "calibration": len(calibration), "invalid": invalid,
        "calibration_nulls": truth.count(0), "fit_nulls": sum(row.target == 0 for row in fit),
        "identical_shuffled": sum(row.cell.query == fit[shuffle[i]].cell.query for i, row in enumerate(fit)),
    }


def trained(info, series):
    if (
        set(info["choices"]) != set(study.TRAINED) or set(info["thresholds"]) != set(study.CALIBRATED)
        or info["checkpoints"] != series.digest or info["chunks"] != len(series)
    ):
        raise ValueError("Unsealed routing policies")
    result = {}
    for k, pos in info["choices"].items():
        if series.entries[pos].meta["arm"] != k or series.entries[pos].meta["stop"] != info["steps"]:
            raise ValueError("Incomplete router checkpoint")
        result[k] = restore(series.payload(pos), info["steps"])[0]
    return result
