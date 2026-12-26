import argparse
import copy
import hashlib
import inspect
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adaptive_s2s.streaming_affect import (
    ConversationHead,
    EncoderConfig,
    StreamingAffect,
)


def assemble(path):
    if not path.is_file():
        parts = sorted(path.parent.glob(path.name + ".part*"))
        if not parts:
            raise FileNotFoundError(path)
        with path.open("wb") as dest:
            for part in parts:
                dest.write(part.read_bytes())


def dataset(path, device, exclude_ravdess=False):
    assemble(path)
    with np.load(path) as f:
        lengths = f["ticks"]
        data = torch.zeros(len(lengths), int(lengths.max()) * 4, f["frames"].shape[1])
        mask = torch.arange(data.size(1))[None, :] < torch.from_numpy(lengths[:, None]) * 4
        data[mask] = torch.from_numpy(f["frames"]).float() / 31.75
        keep = (f["classes"] == 6) if exclude_ravdess else np.ones(len(data), bool)
        train = torch.from_numpy(np.flatnonzero(f["train"] & keep))
        valid = torch.from_numpy(np.flatnonzero(~f["train"] & keep))
        teacher = torch.from_numpy(f["teacher"]).float()
        teacher = F.normalize((teacher - teacher[train].mean(0)) / teacher[train].std(0).clamp_min(1e-5))
        fields = [data, mask[:, ::4], *(torch.from_numpy(f[k]) for k in ("y", "classes", "votes")), teacher]
        if "posterior" in f:
            posterior = torch.from_numpy(f["posterior"].astype(np.float32))
            if not torch.allclose(posterior[train].sum(1), torch.ones(len(train)), atol=1e-3) or posterior[valid].any():
                raise ValueError("Invalid out-of-fold distillation targets")
            fields.append(posterior)
        return tuple(x.to(device) for x in fields), train.to(device), valid.to(device)


class GainViews:
    def __init__(self, path, train_ids, probability, seed):
        if not 0 < probability <= 1:
            raise ValueError("Gain probability must be in (0, 1]")
        self.probability = probability
        device = train_ids.device
        self.rng = torch.Generator(device=device).manual_seed(seed + 211)
        with np.load(path) as data:
            if "gain_views" not in data or not data["train"][train_ids.cpu().numpy()].all():
                raise ValueError("Gain control requires training-only variants")
            train = data["train"]
            length = data["ticks"] * train * 4
            raw = data["gain_views"]
            if raw.shape != (len(data["gain_modes"]), length.sum(), 42) or not len(raw) or raw.dtype != np.int8:
                raise ValueError("Invalid gain archive")
            self.views = torch.from_numpy(raw).to(device)
            self.offsets = torch.from_numpy(length.cumsum() - length).to(device)

    def augment(self, x, valid, indices):
        device = x.device
        active = valid.repeat_interleave(4, 1)
        choose = torch.randint(len(self.views), (len(x), 1), device=device, generator=self.rng)
        replace = torch.rand((len(x), 1), device=device, generator=self.rng) < self.probability
        at = self.offsets[indices, None] + torch.arange(x.size(1), device=device)
        alternative = self.views[choose, at.masked_fill(~active, 0)].float() / 31.75
        return torch.where((replace & active).unsqueeze(2), alternative, x)


def distort(x, valid, strength):
    if strength == 0:
        return x
    b, t, d = x.shape
    device = x.device
    rand = lambda: torch.rand((b, 1, 1), device=device)
    bands = torch.arange(d, device=device)[None, None, :]
    mel = 32
    gain = strength * (rand() - 0.5) * 0.36
    slope = strength * (rand() - 0.5) * 0.42
    x = x + (bands < mel) * (gain + slope * (bands / mel - 0.5))
    x = x + strength * 0.04 * torch.randn_like(x)
    distance = (bands - rand() * mel).abs()
    freq = (distance < rand() * (0.09 * mel * strength)) & (bands < mel)
    times = torch.arange(t, device=device)[None, :, None]
    length = valid.sum(1)[:, None, None] * 4
    time_mask = (times - rand() * length).abs() < rand() * strength * 5
    return x.masked_fill(freq | time_mask, 0)


def warp(frames, valid, amount):
    if amount == 0:
        return frames, valid
    b, t, n = frames.shape
    device = frames.device
    ratio = 1 + amount * (torch.rand(b, 1, device=device) - 0.5) * 0.22
    formant = 1 + amount * (torch.rand(b, 1, device=device) - 0.5) * 0.14
    sizes = valid.sum(1, keepdim=True)
    changed = (sizes / ratio).round().clamp(min=1, max=t // 4)
    valid = torch.arange(t // 4, device=device)[None] < changed
    time_index = torch.arange(t, device=device)[None] * ((sizes * 4 - 1) / (changed * 4 - 1))
    band = torch.arange(n, device=device)[None]
    acoustic_index = ((band + 1) * formant - 1).clamp(min=0, max=31)
    freq_index = torch.where(band < 32, acoustic_index, band)
    grid = torch.stack((freq_index[:, None].expand(-1, t, -1) * (2 / (n - 1)) - 1,
                        time_index[:, :, None].expand(-1, -1, n) * (2 / (t - 1)) - 1), -1)
    sampled = F.grid_sample(frames[:, None], grid, align_corners=True, padding_mode="border")
    return sampled[:, 0].masked_fill(~valid.repeat_interleave(4, 1).unsqueeze(-1), 0), valid


def classify(logits, sizes):
    return logits.float().masked_fill(torch.arange(8, device=sizes.device)[None] >= sizes[:, None], -1e4)


def speaker_indices(path, rows):
    with np.load(path) as data:
        ids = data["ids"]
        corpus = data["classes"]
        train = data["train"]
    keys = np.array(["_".join(s.split("_")[:2]) for s in ids])
    selected = rows.cpu().numpy()
    if not train[selected].all() or set(keys[selected]) & set(keys[~train]):
        raise ValueError("Speaker objectives require disjoint training speakers")
    _, first, index = np.unique(keys[selected], return_index=True, return_inverse=True)
    targets = torch.full((len(ids),), -1, dtype=torch.long)
    targets[selected] = torch.from_numpy(index)
    return targets, torch.from_numpy(corpus[selected[first]])


def cross_speaker_loss(z, speakers, labels, corpus):
    embedding = F.normalize(z.float())
    logits = (embedding @ embedding.T).float() / 0.1
    valid = (speakers[:, None] != speakers) & (corpus[:, None] == corpus)
    positive = valid & (labels[:, None] == labels)
    count = positive.sum(1)
    logp = F.log_softmax(logits.masked_fill(~valid, -1e4), dim=1)
    loss = -(logp * positive).sum(1) / count.clamp_min(1)
    return loss.sum() / (count > 0).sum().clamp_min(1)


class SpeakerCritic(nn.Module):
    def __init__(self, path, rows, features):
        super().__init__()
        targets, corpus = speaker_indices(path, rows)
        self.register_buffer("targets", targets)
        self.register_buffer("corpus", corpus)
        self.hidden = nn.Linear(features, 192)
        self.head = nn.Linear(192, len(corpus))

    def objectives(self, z, size, rows):
        outside = size[:, None] != self.corpus[None, :]
        supervised = self.head(F.silu(self.hidden(z.detach()))).float().masked_fill(outside, -1e4)
        discriminator = F.cross_entropy(supervised, self.targets[rows])
        features = F.linear(z, self.hidden.weight.detach(), self.hidden.bias.detach())
        logits = F.linear(F.silu(features), self.head.weight.detach(), self.head.bias.detach())
        logp = F.log_softmax(logits.float().masked_fill(outside, -1e4), -1)
        divergence = (logp.exp() * logp).sum(1) + (~outside).sum(1).float().log()
        return discriminator, divergence.mean()


class PodcastTargets:
    def __init__(self, path, device, count):
        with np.load(path) as data:
            if str(data["split"]) != "train" or "podcast" not in data:
                raise ValueError("Podcast transfer requires training-only soft labels")
            self.meta = json.loads(str(data["podcast_meta"]))
            self.values = torch.from_numpy(data["podcast"]).float().to(device)
            self.valid = torch.from_numpy(data["podcast_mask"]).to(device)
        if (set(self.meta) != {"Categorical", "Multi-Attributes"} or self.valid.dtype != torch.bool
                or self.valid.shape != (count,) or self.values.shape != (count, 11)
                or not torch.isfinite(self.values).all() or self.values[~self.valid].count_nonzero() or self.valid.sum() < 2):
            raise ValueError("Invalid conversational teacher targets")
        dimensions = self.values[self.valid, 8:]
        self.center = dimensions.mean(0)
        self.scale = dimensions.std(0).clamp_min(0.02)
        self.values[self.valid, 8:] = (dimensions - self.center) / self.scale

    def decode(self, prediction):
        return prediction[:, 8:] * self.scale + self.center

    def loss(self, ids, prediction):
        target = self.values[ids]
        valid = self.valid[ids]
        category = F.kl_div(F.log_softmax(prediction[:, :8] / 2, dim=1),
                            F.softmax(target[:, :8] / 2, dim=1), reduction="none").sum(1) * 4
        dimension = F.smooth_l1_loss(prediction[:, 8:], target[:, 8:], reduction="none").mean(1)
        return ((dimension + category) * valid).sum() / valid.sum().clamp_min(1)

    def checkpoint(self, projection):
        return {"weight": projection.weight.detach().cpu().float(), "bias": projection.bias.detach().cpu().float(),
                    "center": self.center.cpu(), "scale": self.scale.cpu(), "teachers": self.meta}


class ConversationBatches:
    def __init__(self, path, device, seed):
        assemble(path)
        self.rng = torch.Generator(device=device).manual_seed(seed + 1024)
        with np.load(path) as f:
            if str(f["split"]) != "train":
                raise ValueError("Conversation supervision must be restricted to the training split")
            ticks = torch.from_numpy(f["ticks"]).to(device)
            lengths = torch.from_numpy(f["length"]).to(device)
            if not ((lengths > 0) & (ticks >= lengths) & (ticks <= 80)).all():
                raise ValueError("Invalid supervision window")
            self.y = torch.from_numpy(f["labels"]).float().to(device)
            self.x = torch.from_numpy(f["frames"]).to(device)
            if self.x.shape != (int(ticks.sum()) * 4, 42) or self.y.shape != (len(ticks), 9):
                raise ValueError("Mismatched conversation supervision dimensions")
            self.index_sha = str(f["sha"])
        n = int(ticks.max())
        t = torch.arange(n, device=device)[None]
        self.context = t < ticks[:, None]
        self.mask = self.context & (t >= (ticks - lengths)[:, None])
        self.offsets = (ticks.cumsum(0) - ticks) * 4
        self.indices = torch.arange(n * 4, device=device)
        positive = (self.y == 1).sum(0)
        negative = (self.y == 0).sum(0)
        if not ((positive > 0) & (negative > 0)).all():
            raise ValueError("Conversation tasks must have both classes")
        self.weight = (negative / positive).sqrt().clamp(1, 10)
        self.task_weight = len(ticks) / (positive + negative)

    def loss(self, model, head, count, podcast=None, attribute_head=None, weight=0.0):
        ids = torch.randint(len(self.y), (count,), device=self.y.device, generator=self.rng)
        positions = self.offsets[ids, None] + self.indices[None]
        x = self.x[positions.clamp_max(len(self.x) - 1)].float() / 31.75
        mask, y = self.mask[ids], self.y[ids]
        x = x.masked_fill(~self.context[ids].repeat_interleave(4, 1)[:, :, None], 0)
        h, _ = model.encode(distort(x, self.context[ids], 0.5))
        scores = head(h, mask).float()
        loss = F.binary_cross_entropy_with_logits(scores, y.clamp_min(0), pos_weight=self.weight, reduction="none")
        total = (loss * (y >= 0) * self.task_weight).mean()
        if podcast is not None:
            attributes = attribute_head(model.pool(h, mask)).float()
            total = total + weight * podcast.loss(ids, attributes)
        return total


def retime(targets, original, current):
    index = torch.arange(targets.size(1), device=targets.device)
    span = (original.sum(1, keepdim=True) - 1).clamp_min(0)
    step = span / (current.sum(1, keepdim=True) - 1).clamp_min(1)
    position = (step * index).minimum(span).masked_fill(~current, 0)
    left = position.long()
    right = (left + 1).minimum(span)
    rows = torch.arange(len(targets), device=targets.device)[:, None]
    output = torch.lerp(targets[rows, left].float(), targets[rows, right].float(), (position - left).unsqueeze(-1))
    return output.masked_fill(~current.unsqueeze(2), 0)


class Timeline(nn.Module):
    def __init__(self, path, device, seed, width):
        super().__init__()
        from adaptive_s2s.speaker_change import HISTORY_TICKS, WINDOWS

        assemble(path)
        with np.load(path) as data:
            if str(data["split"]) != "train" or int(data["burn_in"]) != 8 or int(data["lag"]) != 2:
                raise ValueError("Expected only training windows with a 160 ms delayed target and 640 ms history")
            x, y, turns = data["windows"], data["events"], data["turns"]
            lengths, shift = data["lengths"], data["shift"]
        if (x.dtype != np.int8 or turns.dtype != np.int8 or x.shape != (len(y), 256, 42)
                or y.shape != (len(y), 54, 5) or not np.isin(y, (-1, 0, 1)).all()
                or turns.shape != (len(shift), HISTORY_TICKS * 4, 42) or lengths.shape != (len(turns),)
                or lengths.dtype.kind not in "iu" or not np.all((lengths > 0) & (lengths <= HISTORY_TICKS))
                or shift.ndim != 1 or set(shift.tolist()) != {0, 1}):
            raise ValueError("Corrupt timeline training data")
        self.frames = torch.from_numpy(x).to(device)
        self.labels = torch.from_numpy(y).to(device)
        self.turns = torch.from_numpy(turns).to(device)
        self.lengths = torch.from_numpy(lengths).to(device)
        self.shift = torch.as_tensor(shift, device=device, dtype=torch.float32)
        positive = (self.labels == 1).sum((0, 1))
        negative = (self.labels == 0).sum((0, 1))
        if not ((positive > 0) & (negative > 0)).all():
            raise ValueError("Insufficient event labels")
        self.weight = (negative / positive).sqrt().clamp(1, 8)
        self.rng = torch.Generator(device=device).manual_seed(seed + 64)
        self.local = nn.Linear(width, 5, device=device)
        self.turn = nn.Linear(len(WINDOWS) * width, 1, device=device)

    def loss(self, model, count):
        from adaptive_s2s.speaker_change import shift_features

        i = torch.randint(len(self.frames), (count,), device=self.frames.device, generator=self.rng)
        j = torch.randint(len(self.turns), (count,), device=self.frames.device, generator=self.rng)
        ticks = model.encode(self.frames[i].float() / 31.75)[0]
        targets = self.labels[i].float()
        score = self.local(ticks[:, 10:]).float()
        bce = F.binary_cross_entropy_with_logits(score, targets.clamp_min(0), reduction="none", pos_weight=self.weight)
        mask = targets >= 0
        events = ((bce * mask).sum((0, 1)) / mask.sum((0, 1)).clamp_min(1)).mean()
        h = model.encode(self.turns[j].float() / 31.75)[0]
        p = self.turn(shift_features(h, self.lengths[j])).squeeze(-1).float()
        return events + 0.5 * F.binary_cross_entropy_with_logits(p, self.shift[j])


class Retention:
    @torch.no_grad()
    def __init__(self, model, x, valid, train, batch):
        training = model.training
        model.eval()
        width = model.cfg.width
        self.targets = torch.zeros((*valid.shape, width), device=x.device, dtype=torch.float16)
        total = torch.zeros(width, device=x.device)
        for ids in train.split(batch):
            h = model.encode(x[ids])[0].masked_fill(~valid[ids].unsqueeze(-1), 0)
            self.targets[ids] = h.half()
            total += h.sum((0, 1))
        model.train(training)
        self.center = total / valid[train].sum()
        if not self.center.isfinite().all():
            raise ValueError("Invalid clean training targets")

    def loss(self, h, original, current, ids):
        target = retime(self.targets[ids], original, current)
        distance = 1 - F.cosine_similarity(h.float() - self.center, target - self.center, dim=-1)
        return ((distance * current).sum(1) / current.sum(1)).mean()


class Rehearsal:
    def __init__(self, model, path, index_sha, batch, seed):
        device = model.center.device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        with np.load(path) as archive:
            if not index_sha or archive["split"] != "train" or archive["index_sha"] != index_sha:
                raise ValueError("Rehearsal must use the original pretraining index")
            frames = archive["x"]
        if not len(frames) or frames.dtype != np.int8 or frames.shape[1:] != (64, 4, model.cfg.features):
            raise ValueError("Invalid rehearsal window layout")
        self.frames = torch.from_numpy(frames).to(device).flatten(1, 2).float() / 31.75
        valid = torch.ones((len(frames), 64), device=device, dtype=torch.bool)
        rows = torch.arange(len(frames), device=device)
        self.anchor = Retention(model, self.frames, valid, rows, batch)

    def loss(self, model, count):
        ids = torch.randint(len(self.frames), (count,), device=self.frames.device, generator=self.rng)
        h = model.encode(self.frames[ids])[0].float()
        target = self.anchor.targets[ids].float()
        mean = self.anchor.center
        return 1 - F.cosine_similarity(h - mean, target - mean, dim=-1).mean()


class History:
    def __init__(self, path, train_ids, seed, length):
        with np.load(path) as archive:
            ranges, frames = archive["history_ranges"], archive["history_frames"]
            allowed = np.flatnonzero(archive["train"])
        if (length < 32 or ranges.dtype != np.int64 or ranges.shape != (2 * len(allowed), 6)
                or frames.dtype != np.int8 or frames.shape[1:] != (4, 42)
                or not np.array_equal(train_ids.cpu().numpy(), allowed)):
            raise ValueError("Expected two training-only streams per speaker and a 32+ tick history")
        ids, starts, onsets, ends, groups, views = ranges.T
        for view in (0, 1):
            if not np.array_equal(np.sort(ids[views == view]), allowed):
                raise ValueError("Missing or unexpected clip")
        previous = np.r_[0, ends[:-1]]
        edges = np.r_[True, (groups[1:] != groups[:-1]) | (views[1:] != views[:-1])]
        if (not np.array_equal(previous[edges], starts[edges]) or not np.all(np.diff(starts)[~edges[1:]] == 0)
                or not np.all(previous <= onsets) or not np.all(onsets < ends) or ends[-1] != len(frames)):
            raise ValueError("History crosses a speaker or recording boundary")
        device = train_ids.device
        self.frames = torch.from_numpy(frames).to(device)
        self.ranges = torch.from_numpy(ranges).to(device)
        self.offsets = torch.arange(length, device=device)
        self.rng = torch.Generator(device=device).manual_seed(seed + 345)

    def batch(self, selected):
        ids, first, _, end, _, _ = self.ranges[selected].unbind(1)
        begin = torch.maximum(first, end - len(self.offsets))
        index = begin[:, None] + self.offsets
        live = index < end[:, None]
        pool = live & (index >= end[:, None] - 32)
        x = self.frames[index.masked_fill(~live, 0)].masked_fill(~live[:, :, None, None], 0)
        return x.float().flatten(1, 2) / 31.75, live, pool, ids

    def loss(self, model, projection, targets, args):
        choice = torch.randint(len(self.ranges), (args.history_batch,), device=self.frames.device, generator=self.rng)
        x, active, valid, ids = self.batch(choice)
        h, _ = model.encode(distort(x, active, args.augment))
        pooled = model.pool(h, valid)
        return affect_loss(model, projection, pooled, args, *(t[ids] for t in targets))


def affect_loss(model, projection, pooled, args, label, size, votes, target, *extra):
    logits, listener = model.head(pooled), model.listener(pooled)
    logits = classify(logits, size)
    teacher_loss = 1 - F.cosine_similarity(projection(pooled).float(), target).mean()
    hard = F.cross_entropy(logits, label, reduction="none")
    if args.oof_weight:
        if not extra or not 0 <= args.oof_weight <= 1:
            raise ValueError("Supply training-only posterior targets and a weight in [0, 1]")
        knowledge = F.cross_entropy(logits, extra[0], reduction="none")
        hard = torch.lerp(hard, knowledge, args.oof_weight)
    soft = F.cross_entropy(classify(listener, size), votes, reduction="none")
    weight = torch.where(size == 8, args.rav_weight, 1.0)
    loss = ((hard + args.listener_weight * soft) * weight).sum() / weight.sum()
    return loss + args.teacher_weight * teacher_loss


def loss_fn(model, projection, data, args, critic=None, rows=None, progress=0, retain=None, speakers=None):
    x, mask, *targets = data
    original = mask
    x, mask = warp(x, mask, args.warp)
    h, _ = model.encode(distort(x, mask, args.augment))
    pooled = model.pool(h, mask)
    loss = affect_loss(model, projection, pooled, args, *targets)
    if speakers is not None:
        contrast = cross_speaker_loss(pooled, speakers[rows], targets[0], targets[1])
        loss = loss + args.contrast_weight * min(progress / 0.15, 1.0) * contrast
    if critic is not None:
        discriminator, divergence = critic.objectives(pooled, targets[1], rows)
        loss = loss + 0.25 * discriminator + args.speaker_weight * min(progress / 0.25, 1) * divergence
    if retain is not None:
        loss = loss + args.retain_weight * retain.loss(h, original, mask, rows)
    return loss


@torch.no_grad()
def evaluate(model, data, ids, batch_size):
    model.eval()
    raw = torch.cat([model(data[0][i], data[1][i])[0] for i in ids.split(batch_size)])
    labels, sizes = data[2][ids], data[3][ids]
    scores = classify(raw, sizes)
    row = {}
    for n, corpus in [(6, "cremad"), (8, "ravdess")]:
        keep = sizes == n
        if keep.any():
            row[corpus] = {
                "wa": (scores[keep].argmax(1) == labels[keep]).float().mean().item(),
                "ce": F.cross_entropy(scores[keep], labels[keep]).item(),
                "unmasked": (raw[keep].argmax(1) == labels[keep]).float().mean().item(),
            }
    return row


def criterion(metrics):
    return tuple(sum(r[key] for r in metrics.values()) / len(metrics) * direction for key, direction in [("wa", 1), ("ce", -1)])


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def update_groups(model, params, multiplier):
    if not 0 < multiplier <= 1:
        raise ValueError("Layer decay must lie in (0, 1]")
    if multiplier == 1:
        return [{"params": params, "scale": 1.0}]
    levels = [*reversed(model.layers), (model.frame, model.down)]
    assigned = {}
    for depth, part in enumerate(levels, 1):
        for module in part if isinstance(part, tuple) else (part,):
            assigned.update({id(p): depth for p in module.parameters()})
    groups = [[] for _ in range(len(levels) + 1)]
    for p in params:
        groups[assigned.get(id(p), 0)].append(p)
    return [{"params": values, "scale": multiplier ** level} for level, values in enumerate(groups) if values]


def initialize(model, checkpoint):
    source = EncoderConfig(**checkpoint["config"])
    if source.pool_width not in (0, model.cfg.pool_width):
        raise ValueError("Incompatible pooling adapter")
    overrides = {"dropout": model.cfg.dropout, "pool_width": model.cfg.pool_width}
    if asdict(source) | overrides != asdict(model.cfg):
        raise ValueError("Initialization must match the requested encoder configuration")
    fresh = {}
    if not source.pool_width and model.cfg.pool_width:
        fresh = {name: v for name, v in model.state_dict().items() if name.startswith("pool.adapter.")}
    if checkpoint["weights"].keys() != model.state_dict().keys() - fresh.keys():
        raise ValueError("Missing or unexpected checkpoint parameters")
    model.load_state_dict(checkpoint["weights"] | fresh)


def freeze_prefix(model, count):
    if not 0 <= count <= model.cfg.layers:
        raise ValueError("Frozen layer count is outside the encoder")
    parts = [model.frame, model.down, *model.layers[:count]] if count else []
    if count == model.cfg.layers:
        parts.append(model.norm)
    for part in parts:
        part.requires_grad_(False)
    return parts


def train(args, data, train_ids, dev_ids, seed):
    start = time.perf_counter()
    device = data[0].device
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    cfg = EncoderConfig(features=data[0].size(2), width=args.width, layers=args.layers, dropout=args.dropout,
                        pool_width=args.pool_width)
    if args.frozen_layers and not args.init:
        raise ValueError("A frozen prefix needs a pretrained encoder")
    if args.frozen_layers == cfg.layers and (args.timeline or args.rehearsal or args.retain_weight):
        raise ValueError("Acoustic preservation objectives need a trainable encoder")
    model = StreamingAffect(cfg).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
        initialize(model, ckpt)
    else:
        sample = train_ids[: min(4096, len(train_ids))]
        x = data[0][sample][data[1][sample].repeat_interleave(4, dim=1)]
        model.center.copy_(x.mean(0))
        model.scale.copy_(x.std(0).clamp_min(0.1))
    projection = nn.Linear(2 * cfg.width, data[5].size(1)).to(device)
    fixed = freeze_prefix(model, args.frozen_layers)
    params = [p for p in model.parameters() if p.requires_grad] + list(projection.parameters())
    cuda = device.type == "cuda"
    if not 0 <= args.contrast_weight < math.inf:
        raise ValueError("Invalid contrastive weight")
    speakers = speaker_indices(args.data, train_ids)[0].to(device) if args.contrast_weight else None
    critic = None
    if args.speaker_weight:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
            critic = SpeakerCritic(args.data, train_ids, 2 * cfg.width).to(device)
        params.extend(critic.parameters())
    spans = None
    podcast = attributes = None
    if args.podcast_weight < 0 or (args.podcast_weight and not args.spans):
        raise ValueError("Supply annotated spans and a positive podcast weight")
    if args.spans:
        if cfg.features != 42 or not args.cue_weight > 0:
            raise ValueError("Conversation supervision requires 42 acoustic channels and a positive loss weight")
        spans = ConversationBatches(args.spans, device, seed)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
            cues = ConversationHead(cfg.width).to(device)
        averaged_cues = copy.deepcopy(cues).eval().requires_grad_(False)
        params.extend(cues.parameters())
        if args.podcast_weight:
            podcast = PodcastTargets(args.spans, device, len(spans.y))
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
                attributes = nn.Linear(2 * cfg.width, 11).to(device)
            averaged_attributes = copy.deepcopy(attributes).eval().requires_grad_(False)
            params.extend(attributes.parameters())
    timeline = None
    if args.timeline:
        if cfg.features != 42 or args.timeline_batch < 1 or not args.timeline_weight > 0:
            raise ValueError("Timeline training needs acoustic features, a positive batch and weight")
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
            timeline = Timeline(args.timeline, device, seed, cfg.width)
        params.extend(timeline.parameters())
    groups = update_groups(model, params, args.layer_decay)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.decay, betas=(0.9, 0.98), fused=cuda)
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16)
    if args.history_weight < 0 or args.history_batch < 1:
        raise ValueError("Invalid history settings")
    context = History(args.data, train_ids, seed, args.history_ticks) if args.history_weight else None
    if args.smoke:
        train_ids = torch.cat((train_ids[:24], train_ids[-24:]))
        dev_ids = torch.cat((dev_ids[:24], dev_ids[-24:]))
    batches = math.ceil(len(train_ids) / args.batch)
    total = args.epochs * batches
    warmup = max(1, min(3 * batches, int(total * 0.1)))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    history = []
    best = (-1, -math.inf)
    best_epoch = 0
    name = f"{args.name}_{seed}"
    variants = GainViews(args.data, train_ids, args.gain_probability, seed) if args.gain_probability else None
    if args.retain_weight < 0 or (args.retain_weight and not args.init):
        raise ValueError("Representation retention requires a pretrained encoder and a positive loss weight")
    retain = Retention(model, data[0], data[1], train_ids, args.batch) if args.retain_weight else None
    rehearsal = None
    if args.rehearsal:
        if not args.init or args.rehearsal_weight <= 0 or args.rehearsal_batch <= 0:
            raise ValueError("Rehearsal requires a pretrained encoder and positive weight and batch size")
        manifest = ckpt.get("pretraining", {}).get("index_sha")
        rehearsal = Rehearsal(model, args.rehearsal, manifest, args.batch, seed)
    meta = {
        "seed": seed, "config": asdict(cfg), "params": sum(p.numel() for p in model.parameters()),
        "encoder_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "init_sha": digest(args.init) if args.init else None,
        "cue_index_sha": spans.index_sha if spans else None,
        "rehearsal_sha": digest(args.rehearsal) if rehearsal else None,
        "podcast_targets": podcast.meta if podcast else None,
        "timeline_sha": digest(args.timeline) if timeline else None,
        "code_sha": {
            "train_v6.py": args.source_sha or digest(Path(inspect.getfile(train))),
            "streaming_affect.py": digest(Path(inspect.getfile(StreamingAffect))),
        },
        "data_sha": digest(args.data), "device": torch.cuda.get_device_name() if cuda else str(device),
        "n_train": len(train_ids), "n_development": len(dev_ids), "epochs": history,
    }
    print(name, meta["device"], meta["params"], meta["n_train"], meta["n_development"], flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for part in fixed:
            part.eval()
        losses = []
        order = torch.randperm(len(train_ids), device=device, generator=rng)
        for j, idx in enumerate(train_ids[order].split(args.batch)):
            step = (epoch - 1) * batches + j + 1
            factor = min(step / warmup, 1.0) * (0.05 + 0.95 * math.cos(0.5 * math.pi * step / total) ** 2)
            for group in opt.param_groups:
                group["lr"] = args.lr * factor * group["scale"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda, dtype=dtype):
                batch = tuple(d[idx] for d in data)
                if variants:
                    batch = (variants.augment(batch[0], batch[1], idx), *batch[1:])
                loss = loss_fn(model, projection, batch, args, critic, idx, step / total, retain, speakers)
                if context:
                    loss = loss + args.history_weight * context.loss(model, projection, data[2:], args)
                if timeline:
                    loss = loss + args.timeline_weight * timeline.loss(model, args.timeline_batch)
                if rehearsal:
                    loss = loss + args.rehearsal_weight * rehearsal.loss(model, args.rehearsal_batch)
                if spans:
                    loss = loss + args.cue_weight * spans.loss(model, cues, args.cue_batch, podcast, attributes,
                                                               args.podcast_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 3.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.025, 1 / step))
                if spans:
                    torch._foreach_lerp_(list(averaged_cues.parameters()), list(cues.parameters()), max(0.025, 1 / step))
                if podcast:
                    torch._foreach_lerp_(list(averaged_attributes.parameters()), list(attributes.parameters()),
                                         max(0.025, 1 / step))
            losses.append(loss.detach())
        score = evaluate(ema, data, dev_ids, args.batch)
        key = criterion(score)
        entry = {"epoch": epoch, "train_loss": torch.stack(losses).mean().item(), "development": score}
        history.append(entry)
        if key > best:
            best, best_epoch = key, epoch
            extra = {"conversation": {k: v.cpu().half() for k, v in averaged_cues.state_dict().items()}} if spans else {}
            if podcast:
                extra["podcast"] = podcast.checkpoint(averaged_attributes)
            torch.save({"weights": {k: v.cpu().half() for k, v in ema.state_dict().items()}, "config": asdict(cfg),
                        "seed": seed, "epoch": epoch, "model": name, "data_sha": meta["data_sha"],
                        "init_sha": meta["init_sha"], **extra},
                       args.out / f"{name}.pt")
        meta.update(best_epoch=best_epoch, seconds=round(time.perf_counter() - start, 2))
        (args.out / f"{name}.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        print(name, epoch, round(entry["train_loss"], 4), {k: round(v["wa"], 4) for k, v in score.items()},
              "best", best_epoch, f"{meta['seconds']}s", flush=True)


def parse(pretraining=False):
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("development.npz"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--name", default="end")
    p.add_argument("--source-sha")
    p.add_argument("--job")
    p.add_argument("--seeds", nargs="+", type=int, default=[17])
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--pool-width", type=int, default=0)
    p.add_argument("--frozen-layers", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.00045)
    p.add_argument("--decay", type=float, default=0.06)
    p.add_argument("--layer-decay", type=float, default=1.0)
    p.add_argument("--listener-weight", type=float, default=0.35)
    p.add_argument("--teacher-weight", type=float, default=1.0)
    p.add_argument("--rav-weight", type=float, default=1.8)
    p.add_argument("--augment", type=float, default=0.8)
    p.add_argument("--history-weight", type=float, default=0)
    p.add_argument("--history-batch", type=int, default=32)
    p.add_argument("--history-ticks", type=int, default=96)
    p.add_argument("--gain-probability", type=float, default=0.0)
    p.add_argument("--retain-weight", type=float, default=0.0)
    p.add_argument("--timeline", type=Path)
    p.add_argument("--timeline-weight", type=float, default=0.8)
    p.add_argument("--timeline-batch", type=int, default=16)
    p.add_argument("--rehearsal", type=Path)
    p.add_argument("--rehearsal-weight", type=float, default=1.5)
    p.add_argument("--rehearsal-batch", type=int, default=32)
    p.add_argument("--oof-weight", type=float, default=0)
    p.add_argument("--contrast-weight", type=float, default=0.0)
    p.add_argument("--speaker-weight", type=float, default=0)
    p.add_argument("--spans", type=Path)
    p.add_argument("--cue-weight", type=float, default=0.5)
    p.add_argument("--podcast-weight", type=float, default=0)
    p.add_argument("--cue-batch", type=int, default=64)
    p.add_argument("--warp", type=float, default=0)
    p.add_argument("--exclude-ravdess", action="store_true")
    p.add_argument("--control", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--init", type=Path)
    if pretraining:
        p.add_argument("--pretrain-only", action="store_true")
        p.add_argument("--index", type=Path, default=Path("ssl.json"))
        p.add_argument("--lag", type=int, choices=(0, 1, 2), default=2)
        p.add_argument("--pretrain-epochs", type=int, default=12)
        p.add_argument("--pretrain-lr", type=float, default=0.0006)
        p.add_argument("--codes", type=int, default=0)
        p.add_argument("--unit-weight", type=float, default=0.15)
        p.add_argument("--relation-weight", type=float, default=0.0)
        p.add_argument("--masked-fraction", type=float, default=0.0)
    return p.parse_args()


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.smoke:
        raise RuntimeError("Use CUDA for training, or --smoke for a small CPU check")
    data, training, development = dataset(args.data, device, args.exclude_ravdess)
    if args.smoke:
        args.epochs = 2
        args.batch = 16
    for seed in args.seeds:
        train(args, data, training, development, seed)
        if args.control:
            train(argparse.Namespace(**(vars(args) | {"name": args.name + "_control", "teacher_weight": 0.0})),
                  data, training, development, seed)
    finish(args)


def finish(args):
    if args.job:
        outputs = {p.name: digest(p) for p in args.out.iterdir() if p.is_file() and p.name != "complete.json"}
        (args.out / "complete.json").write_text(json.dumps({"job": args.job, "outputs": outputs}, indent=2))


if __name__ == "__main__":
    main(parse())
