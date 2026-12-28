import base64
import copy
import math
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from scripts import reasoning_links_model as prior
    from scripts import reasoning_rehearsal as r
else:
    import reasoning_links_model as prior
    import reasoning_rehearsal as r

wire = r.wire
check = wire.check
sync = prior.synchronize


@torch.no_grad()
def capture(lm, frames, plan):
    device = next(lm.parameters()).device
    cfg = plan["features"]
    width = cfg["width"]
    spans = [wire.Frame(f.prompt, f.ends[-1], 0, len(f.prompt)) for f in frames]
    states = prior.prefill(lm, spans, width)
    ids = torch.tensor([f.prompt for f in frames], device=device)
    lexical = prior.base.normalize(lm.get_input_embeddings()(ids))
    results = []
    for i, (frame, (_, final, _, mid)) in enumerate(zip(frames, states, strict=True)):
        index = list(frame.ends)
        results.append(torch.stack((mid[index], final[index], lexical[i, index])))
    return results


@dataclass(frozen=True)
class Bank:
    values: torch.Tensor
    lengths: torch.Tensor

    def take(self, ids):
        rows = self.values[ids]
        mid, final, lexical = rows.float().unbind(1)
        lengths = self.lengths[ids]
        mask = torch.arange(mid.size(1), device=mid.device) < lengths[:, None]
        loc = torch.arange(len(ids), device=mid.device)
        return prior.Features(final, mask, final[loc, lengths - 1], lexical, mid)


def packed(values, plan):
    size = plan["features"]["max_words"]
    padded = [F.pad(item, (0, 0, 0, size - item.shape[1])) for item in values]
    data = torch.stack(padded).half()
    lengths = torch.tensor([x.size(1) for x in values], device=data.device)
    return Bank(data, lengths)


@torch.no_grad()
def extract(lm, packet, plan, guard, progress=None):
    check(not lm.training and not any(p.requires_grad for p in lm.parameters()), "frozen")
    device = next(lm.parameters()).device
    frames, groups, _ = packet
    cfg = plan["features"]
    bank = torch.zeros(len(frames), 3, cfg["max_words"], cfg["width"], device=device, dtype=torch.float16)
    lengths = torch.tensor([len(f.ends) for f in frames], device=device)
    seen = set()
    sync(device)
    start = time.monotonic()
    for step, group in enumerate(groups, 1):
        guard()
        values = capture(lm, [frames[i] for i in group], plan)
        for i, item in zip(group, values, strict=True):
            check(i not in seen, "duplicate_frame")
            seen.add(i)
            bank[i, :, :item.size(1)] = item
        if progress is not None and (step % 12 == 0 or step == len(groups)):
            sync(device)
            progress(step, len(groups), time.monotonic() - start)
    check(len(seen) == len(frames) and bool(torch.isfinite(bank).all()), "feature_bank")
    probes = {groups[0][0], groups[-1][-1], groups[len(groups) // 2][0]}
    cosine = 1.
    for i in sorted(probes):
        guard()
        item = capture(lm, [frames[i]], plan)[0]
        cosine = min(cosine, F.cosine_similarity(item, bank[i, :, :item.size(1)].float(), dim=-1).min().item())
    check(cosine >= cfg["min_cosine"], "independent_prefill")
    sync(device)
    return Bank(bank, lengths), dict(seconds=time.monotonic() - start, frames=len(frames), batches=len(groups),
                                     independent=len(probes), min_cosine=cosine, block=len(lm.model.layers) // 2)


def spans(start, stop, mask, length):
    size = length.size(-1)
    right = F.pad(stop, (0, size - 1), value=-1e4).unfold(-1, size, 1)
    valid = F.pad(mask, (0, size - 1), value=False).unfold(-1, size, 1)
    scores = start[..., None] + right + length[:, None]
    return scores.masked_fill(~valid[:, None], -1e4).flatten(-2)


@dataclass(frozen=True)
class Writing:
    edit: torch.Tensor
    destinations: torch.Tensor
    source: torch.Tensor
    authority: torch.Tensor
    tags: torch.Tensor
    hidden: torch.Tensor
    edge: torch.Tensor


class Writer(nn.Module):
    def __init__(self, plan):
        super().__init__()
        cfg = plan["structure"]
        width = plan["features"]["width"]
        d = cfg["hidden"]
        self.input = nn.Linear(2 * width, d)
        self.blocks = nn.ModuleList(prior.Context(cfg) for _ in range(cfg["depth"]))
        self.norm = nn.LayerNorm(d)
        self.tag = nn.Linear(d, 7)
        self.effect = nn.Linear(d, 4)
        self.edit = nn.Linear(d, 4)
        self.auth = nn.Linear(d, 5)
        self.edge = nn.Linear(d, 2 * cfg["edge_width"])
        self.address = nn.Linear(d, 8)
        self.length = nn.Parameter(torch.zeros(4, plan["features"]["max_span"]))
        self.relative = nn.Parameter(torch.zeros(2 * cfg["relative"] + 1))
        loc = torch.arange(plan["features"]["max_words"])
        radius = cfg["relative"]
        delta = (loc[None] - loc[:, None]).clamp(-radius, radius) + radius
        self.register_buffer("offsets", F.one_hot(delta, 2 * radius + 1).float(), persistent=False)

    def forward(self, features, isolated=False):
        mask = features.mask
        a, b = (features.lexical, features.lexical) if isolated else (features.middle, features.history)
        x = self.input(torch.cat((a, b), dim=-1))
        for layer in self.blocks:
            x = layer(x, mask, self.offsets)
        x = self.norm(x)
        context = self.effect(x).transpose(1, 2).masked_fill(~mask[:, None], -1e4).softmax(-1) @ x
        edit = self.edit(context)
        auth = self.auth(context.mean(1))
        tags = self.tag(x)
        kind = tags.log_softmax(-1).transpose(1, 2)
        condition = kind[:, 1:3].masked_fill(~mask[:, None], -1e4).softmax(-1)
        left, right = self.edge(x).chunk(2, dim=-1)
        edge = left @ right.transpose(1, 2) / math.sqrt(left.size(-1)) + self.offsets @ self.relative
        edge = (edge + kind[:, 3:5].logsumexp(1)[:, None]).masked_fill(~mask[:, None], -1e4)
        linked = (condition @ edge.softmax(-1)).clamp_min(1e-12).log()
        start, stop = self.address(x).transpose(1, 2).chunk(2, dim=1)
        first = start + torch.cat((linked, kind[:, 5:7]), dim=1)
        scores = spans(first, stop, mask, self.length)
        starts = scores[:, :2].softmax(-1).reshape(len(x), 2, x.size(1), -1).sum(-1)
        destinations = starts @ tags[:, :, 3:5]
        return Writing(edit, destinations, scores, auth, tags, x, edge)


class Request(nn.Module):
    def __init__(self, plan):
        super().__init__()
        width = plan["features"]["width"]
        self.query = nn.Linear(2 * width, len(r.CURRENT))
        self.direction = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 2))

    def forward(self, features, log_rate):
        x = self.query(torch.cat((features.latest, features.mean), -1))
        return x, self.direction(log_rate[:, None])


class Pointer(nn.Module):
    def __init__(self, plan):
        super().__init__()
        d = plan["structure"]["hidden"]
        cfg = plan["features"]
        self.position = nn.Embedding(cfg["max_turns"], d)
        self.pool = nn.Linear(d, 4)
        self.query = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d * 4))
        self.keys = nn.Linear(d, d)
        self.null = nn.Linear(d, 1)
        self.length = nn.Parameter(torch.zeros(8, cfg["max_span"]))

    def forward(self, hidden, mask, history, present):
        n, t = history.shape
        _, w, d = hidden.shape
        x = hidden[history] + self.position.weight[None, :, None]
        valid = mask[history] & present[..., None]
        x = x.flatten(1, 2)
        attn = self.pool(x).transpose(1, 2).masked_fill(~valid.flatten(1)[:, None], -1e4)
        pooled = attn.softmax(-1) @ x
        query = self.query(pooled).reshape(n, 16, d)
        logits = (query @ self.keys(x).transpose(1, 2)) / math.sqrt(d)
        start, stop = logits.reshape(n, 4, 2, 2, t, w).unbind(3)

        def align(tensor):
            return tensor.permute(0, 3, 1, 2, 4).reshape(n * t, 8, w)

        scores = spans(align(start), align(stop), valid.flatten(0, 1), self.length)
        values = scores.reshape(n, t, 4, 2, -1).permute(0, 2, 3, 1, 4).flatten(2)
        return torch.cat((values, self.null(pooled)), -1)


class Primary(nn.Module):
    def __init__(self, plan):
        super().__init__()
        self.writer = Writer(plan)
        self.query = Request(plan)


class Heads(Primary):
    def __init__(self, plan):
        super().__init__(plan)
        self.isolated = copy.deepcopy(self.writer)
        self.links = prior.Relations(plan["features"]["width"], plan["structure"])
        self.unlinked = copy.deepcopy(self.links)
        self.pointer = Pointer(plan)

    def sizes(self):
        count = {name: sum(p.numel() for p in module.parameters()) for name, module in self.named_children()}
        shared = count["query"] + count["writer"]
        return {arm: shared + count.get(arm, 0) for arm in ("edits", "links", "unlinked", "pointer")} | {
            "lexical": count["query"] + count["isolated"]}


@dataclass(frozen=True)
class Layout:
    source: list
    history: torch.Tensor
    present: torch.Tensor
    current: list
    log_rate: torch.Tensor


def layout(order, rows, plan, device):
    limit = plan["features"]["max_turns"]
    index = {}
    locations = [[index.setdefault(j, len(index)) for j in ids[:-1]] for ids in order]
    padded = [loc + [0] * (limit - len(loc)) for loc in locations]
    counts = torch.tensor([len(loc) for loc in locations], device=device)
    log_rate = torch.tensor([math.log(x["ratio"]) if x["valid"] else 0. for x in rows],
                            device=device, dtype=torch.float32)
    return Layout(list(index), torch.tensor(padded, device=device), torch.arange(limit, device=device) < counts[:, None],
                  [x[-1] for x in order], log_rate)


def instructions(writing, roles=None):
    n = len(writing.edit)
    if roles is None:
        roles = writing.destinations.softmax(-1)
    fixed = torch.eye(2, device=roles.device).expand(n, -1, -1)
    values, codes = writing.source.softmax(-1).max(-1)
    matrix = torch.cat((writing.edit.softmax(-1), torch.cat((roles, fixed), dim=1),
                        values[..., None], codes[..., None].float()), -1).tolist()
    return [[[op[:4], op[4:6], op[6], int(op[7])] for op in turn] for turn in matrix]


@torch.no_grad()
def confirmed(lm, tokenizer, heads, text, plan):
    item = r.tokenize(tokenizer, text, plan)
    bank = packed(capture(lm, [item], plan), plan)
    return instructions(heads.writer(bank.take([0])))[0]


@torch.no_grad()
def request(lm, tokenizer, heads, text, ratio, valid, plan):
    r.valid_rate(ratio, valid, plan)
    item = r.tokenize(tokenizer, text, plan)
    bank = packed(capture(lm, [item], plan), plan)
    log_rate = torch.tensor([math.log(ratio) if valid else 0.], device=bank.values.device)
    intent, pace = heads.query(bank.take([0]), log_rate)
    return intent[0].softmax(-1).tolist(), pace[0].softmax(-1).tolist()


def pack(heads, calibration, plan):
    check(not heads.training, "freeze_first")
    state = {}
    for name, tensor in heads.state_dict().items():
        check(tensor.dtype == torch.float32 and bool(tensor.isfinite().all()), "float_parameters")
        raw = tensor.cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
        state[name] = dict(shape=list(tensor.shape), data=base64.b64encode(raw).decode())
    return dict(state=state, calibration=calibration, plan=wire.pin(plan))


def restore(snapshot, plan, device, *, primary=False):
    check(set(snapshot) == {"state", "calibration", "plan"} and snapshot["plan"] == wire.pin(plan),
          "checkpoint_plan")
    heads = Primary(plan) if primary else Heads(plan)
    expected = heads.state_dict()
    supplied = snapshot["state"]
    if primary:
        supplied = {k: v for k, v in supplied.items() if k.startswith(("writer.", "query."))}
    check(set(expected) == set(supplied), "state_keys")
    weights = {}
    for name, entry in supplied.items():
        check(set(entry) == {"data", "shape"} and list(expected[name].shape) == entry["shape"], "weight_shape")
        raw = base64.b64decode(entry["data"], validate=True)
        check(len(raw) == expected[name].numel() * 4, "weight_length")
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(entry["shape"])
        check(bool(tensor.isfinite().all()), "checkpoint_finite")
        weights[name] = tensor
    heads.load_state_dict(weights, strict=True)
    if primary:
        check(sum(p.numel() for p in heads.parameters()) <= plan["runtime"]["max_reader_parameters"], "active_size")
    calibration = snapshot["calibration"]
    check(set(calibration) == set(plan["arms"]), "calibration_arms")
    for record in calibration.values():
        cut = record["cut"]
        check(cut is None or (type(cut) is float and 0 <= cut <= 1.), "threshold")
    return heads.to(device=device).eval().requires_grad_(False), calibration
