import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from inkling_duplex.scope_router import ScopeRouter

if __package__:
    from . import v6_scope_fit as scope
    from . import v6_scope_router_tables as packets
else:
    import v6_scope_fit as scope
    import v6_scope_router_tables as packets


ARMS = ("routed", "outcome", "no_query", "polarity")
SEEDS = scope.SEEDS
BATCH = scope.grounded.BATCH
EPOCHS = scope.grounded.EPOCHS


@dataclass(frozen=True)
class Features:
    hidden: torch.Tensor
    valid: torch.Tensor
    indices: torch.Tensor
    query: torch.Tensor
    similarity: torch.Tensor
    cue: torch.Tensor

    def batch(self, index):
        slots = self.indices.index_select(0, index)
        return (
            self.hidden[slots], self.valid[slots], self.query.index_select(0, index),
            self.similarity.index_select(0, index), self.cue.index_select(0, index),
        )

    def fingerprint(self):
        return scope.audit.hash_tensors(sorted(vars(self).items()))


def _memory(table):
    if set(table) != {*packets.CHAT, "sentences", "request"}:
        raise ValueError("Expected only blind chat and sentence inputs")
    ordered = [sorted(parts) for parts, _, _ in packets.raw_rows(table)]
    sentences = sorted({key for parts in ordered for key in parts})
    index = {part: j for j, part in enumerate(sentences)}
    slots = np.asarray([[index[k] for k in row] for row in ordered], dtype=np.int64)
    ids = np.stack([np.frombuffer(key, np.int64) for key in sentences])
    return ids, slots


@torch.no_grad()
def _isolated(lm, ids, prefix, device):
    lengths = (ids >= 0).sum(1)
    tokens = torch.as_tensor(scope.TOKENS, device=device)
    prefix_ids = torch.as_tensor(prefix, device=device)
    words = torch.as_tensor(ids[:, :int(lengths.max())], device=device)
    hidden = torch.zeros((*words.shape, 1024), dtype=torch.float16, device=device)
    for i, (length, rows) in enumerate(scope.extract.groups(lengths)):
        index = torch.as_tensor(rows, device=device)
        current = words.index_select(0, index)[:, :length]
        packet = torch.cat((prefix_ids.expand(len(rows), -1), current), dim=1)
        _, states = scope.extract._forward(lm, packet, tokens, True)
        if i == 0:
            _, again = scope.extract._forward(lm, packet, tokens, True)
            if not torch.equal(again, states):
                raise ValueError("Repeated isolated layer tap diverged")
        hidden[:, :length].index_copy_(0, index, states[:, len(prefix):])
    if not hidden.isfinite().all():
        raise FloatingPointError("Nonfinite isolated sentence memory")
    return words, hidden


@torch.no_grad()
def _similarity(weight, ids, slots, requests):
    keys = F.normalize(weight[ids.clamp_min(0)].float(), dim=-1)
    query = weight[requests.clamp_min(0)].masked_fill((requests < 0).unsqueeze(-1), 0)
    blocks = []
    for q, locations in zip(query.split(BATCH), slots.split(BATCH), strict=True):
        dots = torch.bmm(
            F.normalize(q.float(), dim=-1), keys[locations].flatten(1, 2).transpose(1, 2)
        ).unflatten(2, (locations.shape[1], ids.shape[1]))
        best = dots.masked_fill((ids[locations] < 0).unsqueeze(1), -torch.inf).amax(3)
        blocks.append(best)
    similarity = torch.cat(blocks)
    if not similarity.isfinite().all() or not query.isfinite().all():
        raise FloatingPointError("Invalid frozen request features")
    return query, similarity


@torch.no_grad()
def extract(lm, embedding, table):
    device = embedding.device
    ids, locations = _memory(table)
    words, hidden = _isolated(lm, ids, packets.common_prefix(table), device)
    indices = torch.as_tensor(locations, device=device)
    width = int((table["request"] >= 0).sum(1).max())
    requests = torch.as_tensor(table["request"][:, :width], device=device)
    query, similarity = _similarity(embedding, words, indices, requests)
    cue = torch.as_tensor(table["cue"], device=device)
    return Features(hidden, words >= 0, indices, query, similarity, cue)


def loss_for(arm, result, target, support):
    target = target.float()
    supervised = arm != "outcome"
    action = F.binary_cross_entropy_with_logits(result.margin, target)
    address = F.cross_entropy(result.scores, support if supervised else torch.zeros_like(support))
    return action + float(supervised) * address


def _train(arm, seed, inputs, labels, support, orders):
    reader = ScopeRouter(seed=seed).to(labels.device)
    params = tuple(reader.parameters())
    opt = torch.optim.AdamW(
        params, lr=scope.grounded.LR, weight_decay=scope.grounded.WEIGHT_DECAY, foreach=False
    )
    epochs = []
    for number, order in enumerate(orders, 1):
        losses, norms = [], []
        for index in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            read = reader(*inputs.batch(index), use_query=arm != "no_query")
            loss = loss_for(arm, read, labels[index], support[index])
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite scope loss")
            loss.backward()
            if any(p.grad is None for p in params):
                raise ValueError("Disconnected router parameter")
            norm = torch.nn.utils.clip_grad_norm_(
                params, scope.grounded.CLIP, foreach=False, error_if_nonfinite=True
            )
            opt.step()
            losses.append(float(loss.detach()) * len(index))
            norms.append(float(norm))
        epochs.append({
            "epoch": number, "steps": len(losses),
            "loss": math.fsum(losses) / len(order), "max_grad_norm": max(norms),
        })
    state = reader.export()
    ScopeRouter.restore(state, labels.device)
    return state, {
        "seed": seed, "epochs": epochs, "reload_exact": True,
        "steps": sum(row["steps"] for row in epochs), "parameters": sum(p.numel() for p in params),
    }


@torch.enable_grad()
def fit(features, target, shuffled, support):
    device = features.hidden.device
    y, control, selected = [torch.as_tensor(x, device=device) for x in (target, shuffled, support)]
    states = {k: [] for k in ARMS}
    report = {k: [] for k in ARMS}
    with torch.autocast(device.type, enabled=False):
        for seed in SEEDS:
            rng = torch.Generator(device="cpu").manual_seed(seed + 10000)
            orders = [
                torch.randperm(len(y), generator=rng, device="cpu").to(device)
                for _ in range(EPOCHS)
            ]
            for arm in ARMS:
                state, stats = _train(
                    arm, seed, features, control if arm == "polarity" else y, selected, orders,
                )
                states[arm].append(state)
                report[arm].append(stats)
    return states, report


def restore(states, device):
    if (
        type(states) is not dict or set(states) != set(ARMS)
        or any(type(v) is not list or len(v) != len(SEEDS) for v in states.values())
    ):
        raise ValueError("Missing router arm or seed")
    return {k: [ScopeRouter.restore(part, device) for part in states[k]] for k in ARMS}


@torch.no_grad()
def predict(states, features):
    device = features.hidden.device
    readers = restore(states, device)
    nets = [model for group in readers.values() for model in group]
    stamp = scope._stamp(nets)
    outputs = {}
    for arm, models in readers.items():
        for model in models:
            batches = {}
            for ix in torch.arange(len(features.cue), device=device).split(BATCH):
                r = model(*features.batch(ix), use_query=arm != "no_query")
                items = {arm: r.margin}
                if arm == "routed":
                    items.update(r.interventions(), weights=r.scores.softmax(1), values=r.values)
                for name, tensor in items.items():
                    batches.setdefault(name, []).append(tensor)
            for name, blocks in batches.items():
                outputs.setdefault(name, []).append(torch.cat(blocks))
    if scope._stamp(nets) != stamp:
        raise ValueError("A router changed while reading the blind panel")
    return {k: torch.stack(rows).cpu().numpy() for k, rows in outputs.items()}


def predict_panel(lm, table, name, states, old):
    embedding = scope._contract(lm)
    frozen = scope._stamp([lm])
    features = extract(lm, embedding, table)
    stamps = {"router": features.fingerprint()}
    values = predict(states, features)
    if name in packets.PAIRED:
        for key, ix in packets.controls(table).items():
            values[key] = values["routed"][:, ix].copy()
    if name in packets.PRIMARY:
        current = scope._restore(old["grounded.pt"], old["cheap.pt"], embedding.device)
        previous = scope._restore(old["readers.pt"], old["reader.pt"], embedding.device)
        baseline, stamps["frozen"] = scope._predict(
            lm, embedding, {k: table[k] for k in packets.CHAT}, current, previous,
        )
        if baseline.keys() & values.keys():
            raise ValueError("Frozen and fitted arm names overlap")
        values.update(baseline)
    if scope._stamp([lm]) != frozen:
        raise ValueError("Backbone changed during inference")
    return values, stamps
