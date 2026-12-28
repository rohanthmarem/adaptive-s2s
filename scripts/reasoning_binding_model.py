import base64
import math
import random
import sys
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from scripts import reasoning_binding_wire as wire
else:
    import reasoning_binding_wire as wire

check = wire.check


def normalize(x):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True).clamp_min(1e-20))).clamp(-5, 5)


@dataclass(frozen=True)
class Features:
    history: torch.Tensor
    mask: torch.Tensor
    latest: torch.Tensor
    lexical: torch.Tensor

    @property
    def end(self):
        last = self.mask.long().sum(1) - 1
        return self.history[torch.arange(len(last), device=last.device), last]

    @property
    def mean(self):
        return self.history.masked_fill(~self.mask[..., None], 0).sum(1) / self.mask.sum(1, keepdim=True)

    def rows(self, indices):
        return Features(*(value[indices] for value in vars(self).values()))

    def validate(self):
        n, length, width = self.history.shape
        check(n > 0 and width > 0 and length > 0 and self.mask.shape == (n, length)
              and self.mask.dtype == torch.bool and self.latest.shape == self.lexical.shape == (n, width), "shape")
        check(bool(self.mask[:, 0].all()) and not bool((~self.mask[:, :-1] & self.mask[:, 1:]).any()), "holes")
        for value in (self.history, self.latest, self.lexical):
            check(value.dtype == torch.float32 and not value.requires_grad and bool(torch.isfinite(value).all()),
                  "features")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def prefill(lm, frames, width):
    device = next(lm.parameters()).device
    ids = torch.tensor([f.prompt for f in frames], device=device)
    hidden = lm.model(input_ids=ids, use_cache=False).last_hidden_state
    check(hidden.shape == (*ids.shape, width), "hidden_width")
    words = lm.get_input_embeddings()(ids)
    check(words.shape == hidden.shape, "embedding_width")
    return [(normalize(hidden[i, f.current]), normalize(hidden[i, f.start:f.stop]),
             normalize(words[i, f.start:f.stop]).mean(0)) for i, f in enumerate(frames)]


@torch.no_grad()
def extract(lm, frames, plan, guard, progress=None):
    check(not lm.training and not any(p.requires_grad for p in lm.parameters()), "unfrozen_backbone")
    n = len(frames)
    width = plan["features"]["width"]
    device = next(lm.parameters()).device
    length = max(f.stop - f.start for f in frames)
    history = torch.zeros((n, length, width), dtype=torch.float32, device=device)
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
        for i, (current, sequence, bag) in zip(indices, results, strict=True):
            size = len(sequence)
            check(i not in seen and 0 < size <= length, "scatter")
            seen.add(i)
            latest[i] = current
            lexical[i] = bag
            mask[i, :size] = True
            history[i, :size] = sequence
        if progress is not None and (step % 12 == 0 or step == len(batches)):
            synchronize(device)
            progress(step, len(batches), time.monotonic() - start)
    synchronize(device)
    elapsed = time.monotonic() - start
    features = Features(history, mask, latest, lexical)
    check(len(seen) == n, "missing_features")
    features.validate()
    extrema = {min(range(n), key=lambda i: len(frames[i].prompt)),
               max(range(n), key=lambda i: len(frames[i].prompt)), batches[len(batches) // 2][0]}
    leading = {}
    drift = []
    for i, frame in enumerate(frames):
        key = frame.prompt[:frame.current + 1]
        source = leading.setdefault(key, i)
        if i != source:
            drift.append(F.cosine_similarity(latest[i], latest[source], dim=0))
    for i in sorted(extrema):
        guard()
        current, seq, bag = prefill(lm, [frames[i]], width)[0]
        drift.extend((F.cosine_similarity(latest[i], current, dim=0),
                      F.cosine_similarity(history[i, :len(seq)], seq, dim=-1).min(),
                      F.cosine_similarity(lexical[i], bag, dim=0)))
        prefix = frames[i].prompt[:frames[i].current + 1]
        causal = lm.model(input_ids=torch.tensor([prefix], device=device), use_cache=False).last_hidden_state
        drift.append(F.cosine_similarity(latest[i], normalize(causal[0, -1]), dim=0))
    cosine = float(torch.stack(drift).min())
    check(cosine >= .98, "independent_replay")
    return features, dict(seconds=elapsed, texts=n, batches=len(batches), independent=len(extrema),
                          foreground_checks=n - len(leading), min_cosine=cosine)


class Binding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(2, width) / math.sqrt(width))
        self.readout = nn.Linear(width, 3)

    def forward(self, features):
        weights = F.linear(features.history, self.queries).transpose(1, 2)
        weights = weights.masked_fill(~features.mask[:, None], -torch.inf).softmax(-1)
        return self.readout(weights @ features.history)


class Heads(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Linear(width, 5)
        self.binding = Binding(width)
        self.scrambled = Binding(width)
        self.scrambled.load_state_dict(self.binding.state_dict())
        self.end = nn.Linear(width, 6)
        for name in ("mean", "lexical", "latest"):
            head = nn.Linear(width, 6)
            head.load_state_dict(self.end.state_dict())
            setattr(self, name, head)
        self.orientation = nn.Linear(width, 1)

    def slots(self, arm, features):
        if arm in ("binding", "scrambled"):
            return getattr(self, arm)(features)
        if arm == "orientation":
            value = self.orientation(features.end)
            signed = torch.cat((value, -value), 1)
            return torch.stack((signed, -signed), -1) * .5
        check(arm in ("end", "mean", "lexical", "latest"), "head")
        return getattr(self, arm)(getattr(features, arm)).reshape(-1, 2, 3)

    def parameters_by_arm(self):
        return {arm: sum(p.numel() for p in m.parameters()) for arm, m in self.named_children()}


@dataclass(frozen=True)
class Targets:
    current: torch.Tensor
    slots: torch.Tensor
    inverse: torch.Tensor


def targets(labels, pairs, device):
    text, slots, inverse = [], [], []
    for slow, fast in pairs:
        low, high = labels[slow], labels[fast]
        check(all(low[k] == high[k] for k in ("kind", "group", "variant", "rule")), "target_pair")
        explicit = low["kind"] == "override"
        text.append(wire.ACTIONS.index(low["expected"]) + 1 if explicit else 0)
        slots.append([-1, -1] if explicit else [wire.SLOTS.index(r["expected"]) for r in (low, high)])
        inverse.append(low["kind"] == "inverse")
    return Targets(*(torch.tensor(x, device=device) for x in (text, slots, inverse)))


@dataclass(frozen=True)
class Schedule:
    foregrounds: torch.Tensor
    neutral: torch.Tensor
    scrambled: torch.Tensor


def schedule(rows, labels, pairs, cfg, device):
    inputs = {r["id"]: r for r in rows}
    worlds = {}
    for i, (slow, fast) in enumerate(pairs):
        left, right = inputs[slow], inputs[fast]
        check(wire.context(left) == wire.context(right) and left["cue"] == -1 and right["cue"] == 1, "join")
        worlds.setdefault(left["facts"], []).append((i, labels[slow], left["user"]))
    foregrounds, neutral = [], []
    for facts in sorted(worlds):
        explicit, paired, controls, latest = {}, {}, [], set()
        for i, label, user in worlds[facts]:
            if label["kind"] == "override":
                explicit[label["expected"]] = i
            else:
                latest.add(user)
                if label["kind"] == "inverse":
                    paired[label["variant"], label["rule"]] = i
                else:
                    controls.append(i)
        check(len(latest) == 1 and len(explicit) == len(paired) == 4 and len(controls) == 6, "training_layout")
        group = [paired[key] for key in sorted(paired)]
        foregrounds.append([group[0], *(explicit[a] for a in wire.ACTIONS)])
        neutral.append(group + controls)
    count = len(worlds)
    check(count % cfg["world_batch"] == count % 2 == 0, "batch_count")
    swapped = set(random.Random(cfg["seed"]).sample(range(count), count // 2))
    return Schedule(*(torch.tensor(v, device=device) for v in (foregrounds, neutral, [i in swapped for i in range(count)])))


def paired_loss(logits, labels, rank_weight):
    slots = F.cross_entropy(logits.flatten(0, -2), labels.flatten())
    margin = logits[:, :4, :, 0] - logits[:, :4, :, 1]
    direction = 1 - 2 * labels[:, :4:2]
    change = direction * (margin[:, ::2] - margin[:, 1::2])
    return slots + rank_weight * F.softplus(1 - change).mean()


def losses(heads, features, targets, order, indices, cfg):
    selected = order.foregrounds[indices].flatten()
    current = heads.gate(features.latest[selected])
    result = {"gate": F.cross_entropy(current, targets.current[selected])}
    slots = order.neutral[indices]
    x = features.rows(slots.flatten())
    labels = targets.slots[slots]
    scrambled = torch.where(order.scrambled[indices, None, None], labels.flip(2), labels)
    for arm in ("binding", "end", "mean", "lexical", "latest", "scrambled"):
        logits = heads.slots(arm, x).reshape(*labels.shape, 3)
        y = scrambled if arm == "scrambled" else labels
        result[arm] = paired_loss(logits, y, cfg["rank_weight"])
    logits = heads.slots("orientation", features.rows(slots[:, :4].flatten()))
    result["orientation"] = F.cross_entropy(logits.reshape(-1, 2), labels[:, :4].flatten())
    return result


def fit(features, labels, order, plan, guard, progress=None):
    cfg = plan["training"]
    device = features.latest.device
    torch.manual_seed(cfg["seed"])
    heads = Heads(features.latest.shape[1]).to(device)
    groups = [list(m.parameters()) for m in heads.children()]
    optimizer = torch.optim.AdamW(heads.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False)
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
            terms = losses(heads, features, labels, order, chosen, cfg)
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
                                                  steps=steps, first=first, last=last, swaps=int(order.scrambled.sum()))


def temperature(logits, y, cfg):
    options = cfg["temperatures"]
    check(logits.size(0) > 0 and bool(torch.isfinite(logits).all()), "no_calibration")
    nll = [float(F.cross_entropy(logits / t, y)) for t in options]
    check(all(math.isfinite(loss) for loss in nll), "calibration_loss")
    best = min(zip(nll, options, strict=True))
    return dict(value=best[1], nll=best[0], n=len(y))


@torch.no_grad()
def calibrate(heads, features, labels, plan):
    cfg = plan["calibration"]
    results = {"gate": temperature(heads.gate(features.latest), labels.current, cfg)}
    for arm, _ in heads.named_children():
        if arm == "gate":
            continue
        use = labels.inverse if arm == "orientation" else labels.current == 0
        logits = heads.slots(arm, features)[use]
        results[arm] = temperature(logits.flatten(0, 1), labels.slots[use].flatten(), cfg)
    return {a: v["value"] for a, v in results.items()}, results


def choice(probabilities, cfg):
    confidence, predicted = probabilities.max(-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1)
    entropy = entropy / math.log(probabilities.shape[-1])
    valid = (confidence >= cfg["min_probability"]) & (entropy <= cfg["max_normalized_entropy"])
    valid &= torch.isfinite(probabilities).all(-1)
    return predicted, valid


def decide(gate, slots, cue, cfg):
    explicit, confident = choice(gate, cfg)
    active = confident & (explicit != 0)
    row = torch.arange(len(cue), device=cue.device)
    selected = slots[row, (cue == 1).long()]
    move, known = choice(selected, cfg)
    authorized = confident & ~active & (cue.abs() == 1) & known & (move < 2)
    action = torch.where(active, explicit - 1, torch.where(authorized, move, 4))
    route = torch.where(active, 1, torch.where(authorized, 0, 2))
    return torch.stack((action, route), dim=-1)


def probabilities(heads, features, temperatures, arm):
    gate = (heads.gate(features.latest) / temperatures["gate"]).softmax(-1)
    source = "binding" if arm in ("mute", "reversed") else arm
    slots = (heads.slots(source, features) / temperatures[source]).softmax(-1)
    if arm == "mute":
        slots = slots.mean(1, keepdim=True).expand(-1, 2, -1)
    if arm == "reversed":
        slots = slots.flip(1)
    return gate, slots


@torch.no_grad()
def predict(heads, features, temperatures, arms, cfg):
    result = {}
    signs = torch.ones(len(features.latest), device=features.latest.device, dtype=torch.long)
    for arm in arms:
        gate, slots = probabilities(heads, features, temperatures, arm)
        check(bool(torch.isfinite(gate).all() & torch.isfinite(slots).all()), "nonfinite_prediction")
        result[arm] = torch.stack([decide(gate, slots, cue, cfg) for cue in (-signs, signs)], dim=1).tolist()
    return result


def join(predictions, pairs):
    records = []
    for arm, values in predictions.items():
        for ids, decisions in zip(pairs, values, strict=True):
            for ident, (action, route) in zip(ids, decisions, strict=True):
                records.append(dict(id=ident, arm=arm, action=wire.ACTS[action], route=wire.ROUTES[route]))
    return sorted(records, key=lambda r: (r["id"], r["arm"]))


@torch.no_grad()
def select_one(heads, features, temperatures, cue, cfg):
    check(len(features.latest) == 1 and (cue is None or (type(cue) is int and cue in (-1, 1))), "single")
    signs = torch.tensor([cue or 0], device=features.latest.device)
    current, slots = probabilities(heads, features, temperatures, "binding")
    action, route = decide(current, slots, signs, cfg)[0].tolist()
    return wire.ACTS[action], wire.ROUTES[route]


def pack(heads, temperatures):
    check(sys.byteorder == "little", "endianness")
    state = {}
    for name, tensor in heads.state_dict().items():
        check(tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all()), "state")
        data = tensor.detach().cpu().contiguous().numpy().tobytes()
        state[name] = {"shape": list(tensor.shape), "data": base64.b64encode(data).decode()}
    return {"temperatures": temperatures, "state": state}


def restore(payload, plan, device):
    check(sys.byteorder == "little" and set(payload) == {"temperatures", "state"}, "state_format")
    heads = Heads(plan["features"]["width"])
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
                      torch.randn(1, width, generator=rng).to(device), torch.zeros(1, width, device=device))
    options = ("binding", "end")
    measurements = {a: [] for a in options}
    for i in range(-8, plan["runtime"]["timing_pairs"]):
        cue = torch.tensor([1 if i % 4 < 2 else -1], device=device)
        for arm in options[::1 if i % 2 else -1]:
            guard()
            synchronize(device)
            start = time.perf_counter_ns()
            gate, slots = probabilities(heads, sample, temperatures, arm)
            decide(gate, slots, cue, plan["calibration"])[0].tolist()
            synchronize(device)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 0:
                measurements[arm].append(elapsed)
    return {"history_tokens": length, "warmups_each": 8, "milliseconds": measurements}
