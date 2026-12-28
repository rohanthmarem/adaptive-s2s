import base64
import copy
import math
import random
import sys
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from scripts import reasoning_binding_model as base
    from scripts import reasoning_binding_wire as wire
    from scripts import reasoning_links_model as prior
    from scripts import reasoning_records_wire as records
else:
    import reasoning_binding_model as base
    import reasoning_binding_wire as wire
    import reasoning_links_model as prior
    import reasoning_records_wire as records

check = wire.check
MATCHED = records.MATCHED


@dataclass(frozen=True)
class Features(prior.Features):
    words: torch.Tensor

    def rows(self, indices):
        return Features(*(x[indices] for x in vars(self).values()))


@dataclass(frozen=True)
class Bank:
    history: torch.Tensor
    mask: torch.Tensor
    lexical: torch.Tensor
    middle: torch.Tensor
    words: torch.Tensor
    current: torch.Tensor
    positions: torch.Tensor

    def rows(self, indices):
        h, q = self.positions[indices].unbind(-1)
        return Features(self.history[h], self.mask[h], self.current[q], self.lexical[h], self.middle[h], self.words[h])


def index_batch(lm, histories):
    width = lm.get_input_embeddings().weight.size(1)
    frames = [wire.Frame(h.prompt, h.start - 1, h.start, h.stop) for h in histories]
    normalized = prior.prefill(lm, frames, width)
    result = []
    for history, (_, final, _, middle) in zip(histories, normalized, strict=True):
        ids = torch.tensor(history.prompt[history.start:history.stop], device=final.device)
        words = base.normalize(lm.get_input_embeddings()(ids))
        lexical = words[ids.argsort()].mean(0)
        result.append((final, lexical, middle, words))
    return result


def current_batch(lm, sequences):
    inputs = torch.tensor(sequences, device=next(lm.parameters()).device)
    return base.normalize(lm.model(input_ids=inputs, use_cache=False).last_hidden_state[:, -1])


@torch.no_grad()
def extract(lm, packet, plan, guard, progress):
    check(not lm.training and not any(p.requires_grad for p in lm.parameters()), "frozen")
    device = next(lm.parameters()).device
    dtype = next(lm.parameters()).dtype
    width = plan["features"]["width"]
    hs, qs = packet.histories, packet.currents
    n, length = len(hs), max(h.stop - h.start for h in hs)
    final = torch.zeros((n, length, width), device=device)
    mid = torch.zeros_like(final, dtype=dtype)
    words = torch.zeros_like(mid)
    lexical = torch.zeros(n, width, device=device)
    current = torch.zeros(len(qs), width, device=device)
    mask = torch.zeros(n, length, device=device, dtype=torch.bool)
    batch = plan["runtime"]["batch"]
    batches = [list(records.batches(ids, batch)) for ids in ([h.prompt for h in hs], qs)]
    total = sum(map(len, batches))
    start = time.monotonic()
    for i, group in enumerate(batches[0], 1):
        guard()
        data = index_batch(lm, [hs[j] for j in group])
        for j, (end, bag, early, local) in zip(group, data, strict=True):
            k = len(end)
            final[j, :k], mid[j, :k], words[j, :k] = end, early, local
            mask[j, :k] = True
            lexical[j] = bag
        progress(i, total, time.monotonic() - start)
    base.synchronize(device)
    history_seconds = time.monotonic() - start
    for i, group in enumerate(batches[1], len(batches[0]) + 1):
        guard()
        current[group] = current_batch(lm, [qs[j] for j in group])
        progress(i, total, time.monotonic() - start)
    base.synchronize(device)
    elapsed = time.monotonic() - start
    bank = Bank(final, mask, lexical, mid, words, current, torch.tensor(packet.positions, device=device))
    cosines = []
    for j in sorted({0, n // 2, n - 1}):
        guard()
        one = index_batch(lm, [hs[j]])[0]
        k = hs[j].stop - hs[j].start
        actual = (final[j, :k], lexical[j], mid[j, :k], words[j, :k])
        for a, b in zip(one, actual, strict=True):
            cosines.append(F.cosine_similarity(a.float(), b.float(), dim=-1).min())
    for j in sorted({0, len(qs) // 2, len(qs) - 1}):
        guard()
        cosines.append(F.cosine_similarity(current_batch(lm, [qs[j]])[0], current[j], dim=0))
    minimum = float(torch.stack(cosines).min())
    check(minimum >= plan["features"]["min_cosine"] and bool(mask[:, 0].all()), "independent_replay")
    check(all(bool(torch.isfinite(x).all()) for x in (lexical, current)), "nonfinite")
    return bank, dict(seconds=elapsed, histories=n, currents=len(qs), texts=len(packet.pairs),
                      batches=total, min_cosine=minimum, history_seconds=history_seconds,
                      current_seconds=elapsed - history_seconds, independent=len(cosines))


@dataclass(frozen=True)
class Record:
    key: torch.Tensor
    value: torch.Tensor
    evidence: torch.Tensor
    valid: torch.Tensor


@dataclass(frozen=True)
class Read:
    logits: torch.Tensor
    margin: torch.Tensor
    certainty: torch.Tensor
    pointer: torch.Tensor | None = None
    value: torch.Tensor | None = None


def entropy(probabilities):
    return -(probabilities * probabilities.clamp_min(1e-20).log()).sum(-1) / math.log(probabilities.size(-1))


def vote(pointer, value):
    mass = pointer[..., :-1] @ value
    return torch.cat([mass, pointer[..., -1:]], -1).clamp_min(1e-20).log()


def anchor_mask(role):
    inside = role == 2
    return inside & ~F.pad(inside[:, 1:], (0, 1), value=False)


class LocalValue(nn.Module):
    def __init__(self, width, d, radius):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width, d), nn.LayerNorm(d), nn.GELU())
        self.scores = nn.Linear(d, 3)
        self.distance = nn.Parameter(torch.zeros(radius + 1, 3))
        self.output = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, words, inside, delta):
        x = self.project(words.float())
        run = (~inside).long().cumsum(-1)
        scope = (run[:, :, None] == run[:, None, :]) & inside[:, None, :]
        scope = (scope & (delta <= 0)) | (delta == 0)
        bias = self.distance[(-delta).clamp(0, len(self.distance) - 1)].permute(2, 0, 1)
        score = self.scores(x).transpose(1, 2)[:, :, None] + bias
        attention = score.masked_fill(~scope[:, None], -1e4).softmax(-1)
        pooled = (attention @ x[:, None]).transpose(1, 2).flatten(2)
        return self.output(torch.cat((x, pooled), -1)).softmax(-1)


class Records(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        d, k, q = cfg["hidden"], cfg["edge_width"], cfg["query_width"]
        self.radius = cfg["relative"]
        self.project = nn.Linear(2 * width, d)
        self.context = nn.ModuleList(prior.Context(cfg) for _ in range(cfg["depth"]))
        self.norm = nn.LayerNorm(d)
        self.tag = nn.Linear(d, 10)
        self.edges = nn.Linear(d, 6 * k, bias=False)
        self.distance = nn.Parameter(torch.zeros(2 * self.radius + 1, 3))
        self.unattached = nn.Linear(d, 3)
        self.default = nn.Parameter(torch.zeros(2))
        self.mix = nn.Parameter(torch.ones(3))
        self.key = nn.Linear(d, q)
        self.query = nn.Linear(width, q)
        self.no_match = nn.Parameter(torch.zeros(2))
        self.values = LocalValue(width, d, self.radius)

    def write(self, features, mode="records", spans=None):
        mask = features.mask
        x = self.project(torch.cat((features.middle.float(), features.history), -1))
        loc = torch.arange(x.size(1), device=x.device)
        delta = loc[None, :] - loc[:, None]
        r = self.radius
        bins = delta.clamp(-r, r) + r
        offsets = (bins[..., None] == torch.arange(2 * r + 1, device=x.device)).float()
        for block in self.context:
            x = block(x, mask, offsets)
        x = self.norm(x)
        role, sign, neg, end, status = self.tag(x).split((5, 2, 1, 1, 1), -1)
        types = role.log_softmax(-1)
        candidate = end.squeeze(-1) + types[..., 2]
        predicted = role.argmax(-1) if spans is None else spans
        predicted = predicted.masked_fill(~mask, 0)
        valid = mask if self.training and spans is None else anchor_mask(predicted)
        if spans is not None:
            candidate = torch.zeros_like(candidate)
        candidate = candidate.masked_fill(~valid, -1e4)
        q, k = self.edges(x).reshape(*x.shape[:2], 2, 3, -1).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1)) + self.distance[bins].permute(2, 0, 1)
        if mode == "nearest":
            scores = -delta.abs().float().expand_as(scores)
        if mode == "opposite":
            competing = scores + candidate.masked_fill(~mask, -1e4)[:, None, :, None]
            scores = F.pad(competing, (0, 0, 0, 1)).log_softmax(-2)[:, :, :-1]
        role_prior = types[..., [1, 3, 4]].transpose(1, 2)[:, :, None, :]
        scores = (scores + role_prior).masked_fill(~mask[:, None, None, :], -1e4)
        scores = torch.cat((scores, self.unattached(x).transpose(1, 2)[..., None]), -1)
        edges = scores.softmax(-1)
        cue = edges[:, 0, :, :-1] @ sign.softmax(-1)
        approval = edges[:, 1:, :, :-1] @ status.sigmoid()[:, None]
        authority = approval.squeeze(-1) + edges[:, 1:, :, -1] * self.default.sigmoid()[None, :, None]
        weights = F.softplus(self.mix)
        evidence = candidate[:, None] + weights[0] * cue.transpose(1, 2).clamp_min(1e-20).log()
        evidence = evidence + (weights[1:, None] * authority.clamp_min(1e-20).log()).sum(1, keepdim=True)
        key = self.key(edges[:, 0, :, :-1] @ x)
        value = self.values(features.words, predicted == 2, delta)
        result = Record(key, value, evidence, valid)
        return result, (role, sign, neg.squeeze(-1), end.squeeze(-1), status.squeeze(-1), scores)

    def read(self, memory, latest, mode="records"):
        query = self.query(latest)[:, None]
        relevance = (query @ memory.key.transpose(-1, -2)) / math.sqrt(query.shape[-1])
        scores = (memory.evidence + relevance).masked_fill(~memory.valid[:, None], -1e4)
        missing = self.no_match.expand(len(latest), 2)[..., None]
        pointer = torch.cat((scores, missing), -1).softmax(-1)
        if mode == "uniform":
            pointer = pointer.mean(1, keepdim=True).expand_as(pointer)
        logits = vote(pointer, memory.value)
        top = pointer.topk(2, dim=-1).values
        margin = top[..., 0] - top[..., 1]
        confidence = (pointer[..., :-1] * (1 - entropy(memory.value))[:, None]).sum(-1)
        return Read(logits, margin, confidence, pointer, memory.value)


class Heads(nn.Module):
    def __init__(self, plan):
        super().__init__()
        width = plan["features"]["width"]
        self.gate = nn.Linear(width, 5)
        self.links = prior.Relations(width, plan["structure"])
        self.unlinked = copy.deepcopy(self.links)
        self.binding = base.Binding(width)
        self.lexical = nn.Linear(width, 6)
        self.latest = copy.deepcopy(self.lexical)
        self.records = Records(width, plan["records"])
        for arm in MATCHED[1:]:
            setattr(self, arm, copy.deepcopy(self.records))

    def write(self, x, arm):
        if arm in MATCHED or arm in ("uniform", "nearest"):
            head = getattr(self, arm if arm in MATCHED else "records")
            return head.write(x, arm)[0]
        if arm in ("links", "unlinked"):
            return getattr(self, arm)(x, arm)[0]
        if arm == "binding":
            return self.binding(x)
        if arm == "latest":
            return None
        check(arm == "lexical", "arm")
        return self.lexical(x.lexical).view(-1, 2, 3)

    def read(self, memory, latest, arm):
        if arm in MATCHED or arm in ("uniform", "nearest"):
            head = getattr(self, arm if arm in MATCHED else "records")
            return head.read(memory, latest, arm)
        logits = self.latest(latest).view(-1, 2, 3) if arm == "latest" else memory
        p = logits.softmax(-1)
        top = p.topk(2, dim=-1).values
        return Read(logits, top[..., 0] - top[..., 1], 1 - entropy(p[..., :2] / p[..., :2].sum(-1, keepdim=True).clamp_min(1e-20)))

    def predict(self, x, arm):
        return self.read(self.write(x, arm), x.latest, arm)


@dataclass(frozen=True)
class Teaching:
    tags: torch.Tensor
    ends: torch.Tensor
    pointer: torch.Tensor
    grid: torch.Tensor
    current: torch.Tensor
    slots: torch.Tensor
    targets: base.Targets
    swaps: dict


def teaching(rows, keys, packet, labels, bank, split, plan):
    check(split in records.STRUCTURED, "no_eval_structure")
    device = bank.current.device
    length = bank.mask.shape[1]
    by_id = {r["id"]: r for r in rows}
    index, _ = records.labels(rows, keys, split, plan)
    target = base.targets(index, packet.pairs, device)
    worlds = {}
    tags, boundaries, pointers = [], [], []
    for n, ((slow, _), item, (h, _)) in enumerate(zip(packet.pairs, labels, packet.positions, strict=True)):
        claim = index[slow]
        scene = by_id[slow]["facts"]
        grid, neutral, gate = worlds.setdefault(scene, ({}, [], {}))
        axes = item["axes"]
        if axes is not None:
            grid[tuple(axes)] = n
        elif claim["kind"] == "override":
            gate[claim["expected"]] = n
        else:
            neutral.append(n)
        truth = item["tags"]
        frame = packet.histories[h]
        check(len(truth) == frame.stop - frame.start, "matched_tokens")
        tags.append(truth + [records.BLANK] * (length - len(truth)))
        inactive = {block for role, _, _, _, block, status in truth if role in (3, 4) and status == 0}
        ends = [-1] * plan["features"]["max_records"]
        signs = {}
        for j, (role, pair, sign, _, block, _) in enumerate(truth):
            if role == 1 and block not in inactive:
                signs[pair] = sign
            if role == 2:
                ends[pair] = j
        destinations = []
        for cue in (-1, 1):
            choose = [ends[p] for p, s in signs.items() if s == cue]
            destinations.append(choose[0] if len(choose) == 1 else length)
        boundaries.append(ends)
        pointers.append(destinations)
    grids, foreground, slots = [], [], []
    for scene in sorted(worlds):
        grid, others, gate = worlds[scene]
        check(len(grid) == 16 and len(others) == 4 and len(gate) == 4, "training_layout")
        ordered = [grid[key] for key in sorted(grid)]
        grids.append(ordered)
        slots.append(ordered + sorted(others))
        foreground.append([ordered[0], *(gate[a] for a in wire.ACTIONS)])
    def tensor(values):
        return torch.tensor(values, dtype=torch.long, device=device)

    pointer = tensor(pointers)
    neutral = target.current == 0
    check(torch.equal(pointer[neutral] == length, target.slots[neutral] == 2), "pointer_support")
    swaps = {arm: tensor(records.interchanges(arm)).T.contiguous() for arm in MATCHED}
    return Teaching(tensor(tags), tensor(boundaries), pointer, tensor(grids), tensor(foreground),
                    tensor(slots), target, swaps)


def auxiliary(result, tags, mask, cfg):
    role, sign, neg, end, status, edges = result
    types, pair, polarity, negative, block, approved = tags.unbind(-1)
    anchors = anchor_mask(types)
    matched = (pair[:, :, None] == pair[:, None, :]) & (types[:, None] == 1)
    same = block[:, :, None] == block[:, None, :]
    targets = torch.stack((matched, same & (types[:, None] == 3), same & (types[:, None] == 4)), 1)
    hits = torch.cat((targets, ~targets.any(-1, keepdim=True)), -1).float()
    hits = hits / hits.sum(-1, keepdim=True)
    link = -(hits * edges.log_softmax(-1)).sum(-1)
    relation = (link * anchors[:, None]).sum() / (3 * anchors.sum().clamp_min(1))
    def binary(logits, y, use, multiplier=1):
        entries = F.binary_cross_entropy_with_logits(logits, y.float().clamp_min(0), reduction="none")
        return ((1 + (multiplier - 1) * (y > 0)) * entries * use).sum() / use.sum().clamp_min(1)

    role_loss = F.cross_entropy(role.flatten(0, 1), types.masked_fill(~mask, -100).flatten())
    cue = ((polarity + 1) // 2).masked_fill(types != 1, -100)
    sign_loss = F.cross_entropy(sign.flatten(0, 1), cue.flatten())
    return (cfg["role_weight"] * role_loss + cfg["polarity_weight"] * sign_loss
            + cfg["negation_weight"] * binary(neg, negative, mask)
            + cfg["anchor_weight"] * binary(end, anchors, mask, 5)
            + cfg["status_weight"] * binary(status, approved, approved >= 0) + cfg["edge_weight"] * relation)


def restrict(read, ends):
    valid = ends >= 0
    ptr = read.pointer.gather(2, ends.clamp_min(0)[:, None].expand(-1, 2, -1)) * valid[:, None]
    addresses = torch.cat((ptr, (1 - ptr.sum(-1, keepdim=True)).clamp_min(0)), -1)
    contents = read.value.gather(1, ends.clamp_min(0)[..., None].expand(-1, -1, 2))
    return addresses, contents


def hybrid(read, ends, y, swaps):
    pointer, value = restrict(read, ends)
    batch, count = y.shape[:2]
    dest, key, content = swaps
    p = pointer.view(batch, count, 2, -1)[:, key]
    v = value.view(batch, count, -1, 2)[:, content]
    return vote(p, v), y[:, dest], y[:, key]


def paired(logits, y, weight):
    loss = F.cross_entropy(logits.flatten(0, 2), y.flatten())
    margin = logits[:, :16, :, 0] - logits[:, :16, :, 1]
    ordered = margin.view(len(y), 2, 2, 4, 2)
    target = y[:, :16].view(len(y), 2, 2, 4, 2)
    direction = 1 - 2 * target[:, :, 0, :2]
    change = direction * (ordered[:, :, 0, :2] - ordered[:, :, 1, :2])
    return loss + weight * F.softplus(1 - change).mean()


def objective(heads, arm, bank, truth, chosen, cfg, x, ids):
    if arm == "gate":
        latest = truth.current[chosen].flatten()
        return F.cross_entropy(heads.gate(bank.current[bank.positions[latest, 1]]), truth.targets.current[latest])
    y = truth.targets.slots[ids]
    gold = truth.tags[ids.flatten()]
    extra = 0.
    if arm in MATCHED:
        head = getattr(heads, arm)
        memory, output = head.write(x, arm)
        raw = head.read(memory, x.latest, arm)
        logits = raw.logits
        position = truth.pointer[ids.flatten()]
        routing = F.nll_loss(raw.pointer.clamp_min(1e-20).log().flatten(0, 1), position.flatten())
        cross, target, _ = hybrid(raw, truth.ends[ids.flatten()], y, truth.swaps[arm])
        intervention = F.nll_loss(cross.flatten(0, 2), target.flatten())
        extra = (cfg["pointer_weight"] * routing + cfg["interchange_weight"] * intervention
                 + auxiliary(output, gold, x.mask, cfg))
    elif arm in ("links", "unlinked"):
        logits, output = getattr(heads, arm)(x, arm)
        extra = prior.auxiliary(output, gold[..., :4], x.mask, cfg)
    else:
        logits = heads.predict(x, arm).logits
    return paired(logits.view(*y.shape, 3), y, cfg["rank_weight"]) + extra


def fit(bank, truth, plan, guard, progress):
    cfg = plan["training"]
    torch.manual_seed(cfg["seed"])
    device = bank.current.device
    heads = Heads(plan).to(device=device, dtype=torch.float32)
    groups = {name: list(head.parameters()) for name, head in heads.named_children()}
    fast = ("binding", "lexical", "latest", "gate")
    options = [dict(params=p, lr=cfg["lr" if name in fast else "link_lr"]) for name, p in groups.items()]
    optimizer = torch.optim.AdamW(options, weight_decay=cfg["weight_decay"], foreach=False)
    worlds = list(range(len(truth.slots)))
    rng = random.Random(cfg["seed"] + 1)
    check(len(worlds) % cfg["world_batch"] == 0, "batch")
    count = 0
    start = time.monotonic()
    for epoch in range(cfg["epochs"]):
        rng.shuffle(worlds)
        values = []
        for begin in range(0, len(worlds), cfg["world_batch"]):
            guard()
            chosen = torch.tensor(worlds[begin:begin + cfg["world_batch"]], device=device)
            ids = truth.slots[chosen]
            x = bank.rows(ids.flatten())
            optimizer.zero_grad(set_to_none=True)
            losses, norms = [], []
            for arm, parameters in groups.items():
                term = objective(heads, arm, bank, truth, chosen, cfg, x, ids)
                term.backward()
                losses.append(term.detach())
                norms.append(nn.utils.clip_grad_norm_(parameters, cfg["clip"], foreach=False))
            check(bool(torch.isfinite(torch.stack(losses + norms)).all()), "nonfinite_step")
            optimizer.step()
            values.append(torch.stack(losses))
            count += 1
        if epoch in (0, cfg["epochs"] - 1):
            last = dict(zip(groups, torch.stack(values).mean(0).tolist(), strict=True))
            if not epoch:
                first = last
        progress(epoch + 1, cfg["epochs"], time.monotonic() - start)
    base.synchronize(device)
    parameters = {name: sum(p.numel() for p in group) for name, group in groups.items()}
    check(count == cfg["steps"] and len({parameters[a] for a in MATCHED}) == 1, "matched_fit")
    check(all(bool(torch.isfinite(p).all()) for p in heads.parameters()), "nonfinite_weights")
    return heads.eval().requires_grad_(False), dict(steps=count, first=first, last=last, parameters=parameters,
                                                  seconds=time.monotonic() - start, worlds=len(worlds),
                                                  destinations=count * cfg["world_batch"] * 48)


@torch.no_grad()
def audit(heads, bank, truth, plan, guard):
    result = {}
    for arm in MATCHED:
        head = getattr(heads, arm)
        totals = {}
        def collect(name, correct, use=None):
            if use is None:
                use = torch.ones_like(correct, dtype=torch.bool)
            pair = torch.stack(((correct & use).sum(), use.sum()))
            totals[name] = totals.get(name, 0) + pair

        for worlds in truth.slots.split(plan["training"]["world_batch"]):
            guard()
            idx = worlds.flatten()
            x = bank.rows(idx)
            target = truth.targets.slots[idx]
            live = target != 2
            true_pointer = truth.pointer[idx]
            true_span = truth.tags[idx, :, 0]
            memory, _ = head.write(x, arm)
            raw = head.read(memory, x.latest, arm)
            boundaries, _ = head.write(x, arm, spans=true_span)
            anchored = head.read(boundaries, x.latest, arm)
            pointer = raw.pointer.argmax(-1)
            correct = raw.logits.argmax(-1) == target
            hit = pointer == true_pointer
            hard = F.one_hot(true_pointer, num_classes=raw.pointer.shape[-1]).float()
            collect("candidate_recall", memory.valid, anchor_mask(true_span))
            collect("authorized_pointer", hit, live)
            collect("act_given_correct_pointer", correct, live & hit)
            collect("null_recall", hit, ~live)
            collect("predicted", correct, live)
            collect("gold_spans", anchored.logits.argmax(-1) == target, live)
            collect("gold_pointer", vote(hard, raw.value).argmax(-1) == target, live)
            collect("both", vote(hard, anchored.value).argmax(-1) == target, live)
            collect("rotated_pointer", vote(hard.flip(1), raw.value).argmax(-1) == target, live & live.flip(1))
            y = target.view(*worlds.shape, 2)
            ends = truth.ends[idx]
            cross, destination, initial = hybrid(raw, ends, y, truth.swaps["records"])
            answers = cross.argmax(-1)
            changed = destination != initial
            collect("counterfactual_edit_correct", answers == destination, changed)
            collect("irrelevant_edit_correct", answers == destination, ~changed)
            collect("crossed_both_correct", (answers == destination).all(-1))
            addresses, _ = restrict(raw, ends)
            positions = addresses.argmax(-1).view(*worlds.shape, 2)
            actual = (ends[:, None, :] == true_pointer[..., None]).long().argmax(-1).view(*worlds.shape, 2)
            dest, key, value = truth.swaps["records"]
            active = positions[:, dest]
            collect("route_stability", (active == positions[:, key]) & (active == actual[:, dest]))
            collect("rerouting", (active != positions[:, value]) & (active == actual[:, dest])
                    & (positions[:, value] == actual[:, value]))
            blocks = truth.tags[idx, :, 4]
            inactive = truth.tags[idx, :, 5] == 0
            rejected = ((blocks[:, :, None] == blocks[:, None, :]) & inactive[:, None]).any(-1)
            decoys = rejected & (true_span == 2)
            altered = torch.where(decoys[..., None], raw.value.flip(-1), raw.value)
            edited = vote(raw.pointer, altered).argmax(-1)
            collect("inactive_edit_consistency", edited == raw.logits.argmax(-1),
                    decoys.any(-1, keepdim=True).expand_as(edited))
        counts = {name: pair.tolist() for name, pair in totals.items()}
        result[arm] = {name: a / b if b else None for name, (a, b) in counts.items()} | {"counts": counts}
    return result


def pack(heads, calibration):
    state = base.pack(heads, {})
    return {"state": state["state"], "calibration": calibration}


def restore(payload, plan, device):
    check(sys.byteorder == "little" and set(payload) == {"state", "calibration"}, "state_format")
    heads = Heads(plan)
    source = payload["state"]
    reference = heads.state_dict()
    check(set(source) == set(reference), "state_keys")
    for name, tensor in reference.items():
        entry = source[name]
        check(set(entry) == {"shape", "data"} and entry["shape"] == list(tensor.shape), "state_shape")
        data = bytearray(base64.b64decode(entry["data"], validate=True))
        check(len(data) == tensor.numel() * 4, "bytes")
        tensor.copy_(torch.frombuffer(data, dtype=torch.float32).view_as(tensor))
    check(wire.pin(pack(heads, payload["calibration"])) == wire.pin(payload), "reload")
    return heads.eval().requires_grad_(False).to(device), payload["calibration"]
