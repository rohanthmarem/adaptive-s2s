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
else:
    import reasoning_binding_model as base
    import reasoning_binding_wire as wire

check = wire.check
synchronize = base.synchronize


@dataclass(frozen=True)
class Features(base.Features):
    middle: torch.Tensor

    def rows(self, indices):
        return Features(*(value[indices] for value in vars(self).values()))

    def validate(self):
        super().validate()
        check(self.middle.shape == self.history.shape and self.middle.dtype in (torch.float32, torch.float16)
              and not self.middle.requires_grad and bool(torch.isfinite(self.middle).all()), "middle_features")


@torch.no_grad()
def prefill(lm, frames, width):
    device = next(lm.parameters()).device
    ids = torch.tensor([f.prompt for f in frames], device=device)
    layers = lm.model.layers
    captured = []

    def capture(module, args, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    check(len(layers) >= 2, "middle_block")
    hook = layers[len(layers) // 2 - 1].register_forward_hook(capture)
    try:
        final = lm.model(input_ids=ids, use_cache=False).last_hidden_state
    finally:
        hook.remove()
    check(len(captured) == 1 and captured[0].shape == final.shape == (*ids.shape, width), "block_tap")
    words = lm.get_input_embeddings()(ids)
    normalize = base.normalize
    return [(normalize(final[i, f.current]), normalize(final[i, f.start:f.stop]),
             normalize(words[i, f.start:f.stop]).mean(0), normalize(captured[0][i, f.start:f.stop]))
            for i, f in enumerate(frames)]


@torch.no_grad()
def extract(lm, frames, plan, guard, progress=None):
    check(not lm.training and not any(p.requires_grad for p in lm.parameters()), "unfrozen")
    n = len(frames)
    width = plan["features"]["width"]
    device = next(lm.parameters()).device
    length = max(f.stop - f.start for f in frames)
    final = torch.zeros((n, length, width), dtype=torch.float32, device=device)
    mid = torch.zeros_like(final, dtype=next(lm.parameters()).dtype)
    mask = torch.zeros((n, length), dtype=torch.bool, device=device)
    latest = torch.empty((n, width), dtype=torch.float32, device=device)
    lexical = torch.empty_like(latest)
    batches = list(wire.batches(frames, plan["runtime"]["batch"]))
    seen = set()
    synchronize(device)
    start = time.monotonic()
    for step, indices in enumerate(batches, 1):
        guard()
        results = prefill(lm, [frames[i] for i in indices], width)
        for i, (current, sequence, bag, early) in zip(indices, results, strict=True):
            size = len(sequence)
            check(i not in seen and 0 < size <= length, "scatter")
            seen.add(i)
            latest[i] = current
            lexical[i] = bag
            mask[i, :size] = True
            final[i, :size] = sequence
            mid[i, :size] = early
        if progress is not None and (step % 12 == 0 or step == len(batches)):
            synchronize(device)
            progress(step, len(batches), time.monotonic() - start)
    synchronize(device)
    elapsed = time.monotonic() - start
    features = Features(final, mask, latest, lexical, mid)
    check(len(seen) == n, "missing_features")
    features.validate()
    check_rows = {min(range(n), key=lambda i: len(frames[i].prompt)),
                  max(range(n), key=lambda i: len(frames[i].prompt)), batches[len(batches) // 2][0]}
    leading = {}
    origin = [leading.setdefault(f.prompt[:f.current + 1], i) for i, f in enumerate(frames)]
    drift = [F.cosine_similarity(latest, latest[origin], dim=-1).min()]
    for i in sorted(check_rows):
        guard()
        current, seq, bag, early = prefill(lm, [frames[i]], width)[0]
        prefix = frames[i].prompt[:frames[i].current + 1]
        causal = lm.model(input_ids=torch.tensor([prefix], device=device), use_cache=False).last_hidden_state
        for a, b in ((latest[i], current), (final[i, :len(seq)], seq), (mid[i, :len(seq)].float(), early),
                     (lexical[i], bag), (latest[i], base.normalize(causal[0, -1]))):
            drift.append(F.cosine_similarity(a, b, dim=-1).min())
    cosine = float(torch.stack(drift).min())
    check(cosine >= .98, "independent_replay")
    return features, dict(seconds=elapsed, texts=n, batches=len(batches), independent=len(check_rows),
                          foreground_checks=n - len(leading), min_cosine=cosine, block=len(lm.model.layers) // 2)


class Context(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["hidden"]
        self.heads = cfg["heads"]
        self.distance = nn.Parameter(torch.zeros(2 * cfg["relative"] + 1, self.heads))
        self.attention = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d))
        self.mix = nn.Linear(d, d)
        self.feedforward = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, mask, offsets):
        n, length, d = x.shape
        q, k, v = self.attention(x).reshape(n, length, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(d // self.heads)
        scores = scores + (offsets @ self.distance).permute(2, 0, 1)
        weights = scores.masked_fill(~mask[:, None, None, :], -1e4).softmax(-1)
        x = x + self.mix((weights @ v).transpose(1, 2).reshape(n, length, d))
        return x + self.feedforward(x)


class Relations(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        d = cfg["hidden"]
        self.project = nn.Linear(2 * width, d)
        self.context = nn.ModuleList([Context(cfg) for _ in range(cfg["depth"])])
        self.norm = nn.LayerNorm(d)
        self.tag = nn.Linear(d, 11)
        self.edge = nn.Linear(d, 2 * cfg["edge_width"], bias=False)
        self.radius = cfg["relative"]
        self.distance = nn.Parameter(torch.zeros(2 * self.radius + 1))
        self.readout = nn.Linear(2 * d + 1, 3)

    def forward(self, features, mode):
        check(mode in ("links", "unlinked", "nearest"), "relation_mode")
        mask = features.mask
        x = self.project(torch.cat((features.middle.float(), features.history), dim=-1))
        loc = torch.arange(x.size(1), device=x.device)
        delta = loc[None, :] - loc[:, None]
        r = self.radius
        positions = delta.clamp(-r, r) + r
        offsets = (positions[..., None] == torch.arange(2 * r + 1, device=x.device)).float()
        for block in self.context:
            x = block(x, mask, offsets)
        x = self.norm(x)
        role, sign, negation, authority, unary = self.tag(x).split((5, 2, 1, 1, 2), dim=-1)
        types = role.log_softmax(-1)
        evidence = types[..., 1:2] + sign.log_softmax(-1)
        condition = (evidence + authority).masked_fill(~mask[..., None], -1e4).transpose(1, 2).softmax(-1)
        if mode == "nearest":
            scores = -delta.abs().float()[None]
        else:
            left, right = self.edge(x).chunk(2, dim=-1)
            scores = left @ right.transpose(1, 2) / math.sqrt(left.size(-1)) + offsets @ self.distance
        scores = (scores + types[:, None, :, 2]).masked_fill(~mask[:, None, :], -1e4)
        source = condition.mean(1, keepdim=True).expand_as(condition) if mode == "unlinked" else condition
        proposal = source @ scores.softmax(-1)
        weights = (proposal.clamp_min(1e-12).log() + unary.transpose(1, 2)).masked_fill(~mask[:, None, :], -1e4)
        directive = weights.softmax(-1) @ x
        mentioned = (condition * evidence.transpose(1, 2).exp()).sum(-1, keepdim=True)
        slot = self.readout(torch.cat((condition @ x, directive, mentioned), -1))
        return slot, (role, sign, negation.squeeze(-1), scores)


class Heads(nn.Module):
    def __init__(self, plan):
        super().__init__()
        d = plan["features"]["width"]
        self.gate = nn.Linear(d, 5)
        self.binding = base.Binding(d)
        self.end = nn.Linear(d, 6)
        self.lexical = copy.deepcopy(self.end)
        self.latest = copy.deepcopy(self.end)
        self.links = Relations(d, plan["structure"])
        self.unlinked = copy.deepcopy(self.links)

    def slots(self, arm, features):
        if arm in ("links", "unlinked", "nearest"):
            head = self.unlinked if arm == "unlinked" else self.links
            return head(features, arm)[0]
        if arm == "binding":
            return self.binding(features)
        check(arm in ("end", "lexical", "latest"), "head")
        return getattr(self, arm)(getattr(features, arm)).reshape(-1, 2, 3)

    def parameters_by_arm(self):
        return {arm: sum(p.numel() for p in m.parameters()) for arm, m in self.named_children()}


def structural_targets(targets, features):
    n, length = features.mask.shape
    check(n == len(targets) and [len(rows) for rows in targets] == features.mask.sum(1).tolist(), "alignment")
    data = [rows + [[0, -1, 0, 0]] * (length - len(rows)) for rows in targets]
    return torch.tensor(data, dtype=torch.long, device=features.latest.device)


def auxiliary(output, truth, mask, cfg):
    role, sign, negation, scores = output
    types, pair, polarity, negative = truth.unbind(-1)
    condition = (types == 1) & mask
    directive = (types == 2) & mask
    edges = (pair[:, :, None] == pair[:, None, :]) & condition[:, :, None] & directive[:, None, :]
    target = edges.float() / edges.sum(-1, keepdim=True).clamp_min(1)
    relation = -(target * scores.log_softmax(-1)).sum() / condition.sum()
    role_loss = F.cross_entropy(role.reshape(-1, 5), types.masked_fill(~mask, -100).flatten())
    pace = ((polarity + 1) // 2).masked_fill(~condition, -100)
    sign_loss = F.cross_entropy(sign.reshape(-1, 2), pace.flatten())
    neg_loss = (F.binary_cross_entropy_with_logits(negation, negative.float(), reduction="none") * mask).sum() / mask.sum()
    return (cfg["role_weight"] * role_loss + cfg["polarity_weight"] * sign_loss
            + cfg["negation_weight"] * neg_loss + cfg["edge_weight"] * relation)


def losses(heads, features, targets, order, indices, annotations, cfg):
    selected = order.foregrounds[indices].flatten()
    current = heads.gate(features.latest[selected])
    result = {"gate": F.cross_entropy(current, targets.current[selected])}
    slots = order.neutral[indices]
    x = features.rows(slots.flatten())
    labels = targets.slots[slots]
    gold = annotations[slots.flatten()]
    for arm in ("binding", "end", "lexical", "latest", "links", "unlinked"):
        if arm in ("links", "unlinked"):
            logits, output = getattr(heads, arm)(x, arm)
            extra = auxiliary(output, gold, x.mask, cfg)
        else:
            logits = heads.slots(arm, x)
            extra = 0.
        result[arm] = base.paired_loss(logits.reshape(*labels.shape, 3), labels, cfg["rank_weight"]) + extra
    return result


def fit(features, labels, order, annotations, plan, guard, progress=None):
    cfg = plan["training"]
    device = features.latest.device
    torch.manual_seed(cfg["seed"])
    heads = Heads(plan).to(device=device, dtype=torch.float32)
    groups = [list(m.parameters()) for m in heads.children()]
    options = [{"params": group, "lr": cfg["link_lr"] if name in ("links", "unlinked") else cfg["lr"]}
               for (name, _), group in zip(heads.named_children(), groups, strict=True)]
    optimizer = torch.optim.AdamW(options, weight_decay=cfg["weight_decay"], foreach=False)
    rng = random.Random(cfg["seed"] + 1)
    worlds = list(range(len(order.foregrounds)))
    batch = cfg["world_batch"]
    first, last, steps = {}, {}, 0
    start = time.monotonic()
    for epoch in range(cfg["epochs"]):
        rng.shuffle(worlds)
        values = []
        for begin in range(0, len(worlds), batch):
            guard()
            chosen = torch.tensor(worlds[begin:begin + batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            terms = losses(heads, features, labels, order, chosen, annotations, cfg)
            total = torch.stack(list(terms.values()))
            values.append(total.detach())
            total.sum().backward()
            norms = [nn.utils.clip_grad_norm_(p, cfg["clip"], foreach=False) for p in groups]
            check(bool(torch.isfinite(torch.cat((total.detach(), torch.stack(norms)))).all()), "nonfinite_step")
            optimizer.step()
            steps += 1
        if epoch in (0, cfg["epochs"] - 1):
            record = dict(zip(terms, torch.stack(values).mean(0).tolist(), strict=True))
            if epoch == 0:
                first = record
            last = record
        if progress:
            progress(epoch + 1, cfg["epochs"], time.monotonic() - start)
    synchronize(device)
    check(all(bool(torch.isfinite(p).all()) for p in heads.parameters()), "nonfinite_head")
    return heads.eval().requires_grad_(False), dict(seconds=time.monotonic() - start, parameters=heads.parameters_by_arm(),
                                                  steps=steps, first=first, last=last, worlds=len(worlds))


pack = base.pack
calibrate = base.calibrate


def probabilities(heads, features, temperatures, arm):
    source = "links" if arm in ("mute", "reversed", "nearest") else arm
    gate = (heads.gate(features.latest) / temperatures["gate"]).softmax(-1)
    logits = heads.slots("nearest" if arm == "nearest" else source, features)
    slots = (logits / temperatures[source]).softmax(-1)
    if arm == "mute":
        slots = slots.mean(1, keepdim=True).expand_as(slots)
    elif arm == "reversed":
        slots = slots.flip(1)
    return gate, slots


def unchecked(probabilities):
    classes = torch.arange(probabilities.shape[-1], device=probabilities.device)
    return (classes == probabilities.argmax(-1, keepdim=True)).float()


def diagnostic(gate, slots, name):
    check(name in ("", "raw", "slot", "slot_only", "gate_only"), "diagnostic")
    if name == "slot":
        gate = torch.zeros_like(gate)
        gate[:, 0] = 1.
    elif name in ("raw", "slot_only"):
        gate = unchecked(gate)
    if name in ("raw", "slot", "gate_only"):
        slots = unchecked(slots)
    return gate, slots


@torch.no_grad()
def predict(heads, features, temperatures, arms, cfg):
    result, cache = {}, {}
    signs = torch.ones(len(features.latest), device=features.latest.device, dtype=torch.long)
    for name in arms:
        arm, _, variant = name.partition("_")
        if arm not in cache:
            pair = probabilities(heads, features, temperatures, arm)
            check(all(bool(torch.isfinite(v).all()) for v in pair), "nonfinite_prediction")
            cache[arm] = pair
        gate, slots = diagnostic(*cache[arm], variant)
        values = [base.decide(gate, slots, cue, cfg) for cue in (-signs, signs)]
        result[name] = torch.stack(values, dim=1).tolist()
    return result


@torch.no_grad()
def select_one(heads, features, temperatures, cue, cfg):
    check(len(features.latest) == 1 and (cue is None or (type(cue) is int and cue in (-1, 1))), "single")
    signs = torch.tensor([cue or 0], device=features.latest.device)
    current, slots = probabilities(heads, features, temperatures, "links")
    action, route = base.decide(current, slots, signs, cfg)[0].tolist()
    return wire.ACTS[action], wire.ROUTES[route]


def restore(payload, plan, device):
    check(sys.byteorder == "little" and set(payload) == {"temperatures", "state"}, "state_format")
    heads = Heads(plan)
    source = payload["state"]
    temperatures = payload["temperatures"]
    check(set(temperatures) == {arm for arm, _ in heads.named_children()} and
          all(type(t) in (float, int) and t in plan["calibration"]["temperatures"] for t in temperatures.values()),
          "temperature_state")
    reference = heads.state_dict()
    check(set(reference) == set(source), "state_keys")
    for name, value in reference.items():
        entry = source[name]
        check(set(entry) == {"shape", "data"} and entry["shape"] == list(value.shape), "state_shape")
        data = bytearray(base64.b64decode(entry["data"], validate=True))
        check(len(data) == value.numel() * 4, "bytes")
        value.copy_(torch.frombuffer(data, dtype=torch.float32).view_as(value))
    check(wire.pin(pack(heads, temperatures)) == wire.pin(payload), "reload")
    return heads.eval().requires_grad_(False).to(device), temperatures


@torch.no_grad()
def cost(heads, temperatures, plan, device, guard):
    width = plan["features"]["width"]
    rng = torch.Generator(device="cpu").manual_seed(plan["training"]["seed"])
    length = 48
    sample = Features(torch.randn(1, length, width, generator=rng).to(device),
                      torch.ones(1, length, dtype=torch.bool, device=device),
                      torch.randn(1, width, generator=rng).to(device), torch.zeros(1, width, device=device),
                      torch.randn(1, length, width, generator=rng).to(device))
    options = ("links", "unlinked", "binding")
    measurements = {a: [] for a in options}
    for i in range(-8, plan["runtime"]["timing_pairs"]):
        cue = torch.tensor([1 if i % 2 else -1], device=device)
        start_idx = i % 3
        for arm in options[start_idx:] + options[:start_idx]:
            guard()
            synchronize(device)
            start = time.perf_counter_ns()
            gate, slots = probabilities(heads, sample, temperatures, arm)
            base.decide(gate, slots, cue, plan["calibration"])[0].tolist()
            synchronize(device)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 0:
                measurements[arm].append(elapsed)
    return {"history_tokens": length, "warmups_each": 8, "milliseconds": measurements}
