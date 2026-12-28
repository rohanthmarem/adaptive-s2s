import math
import random
import time
from dataclasses import dataclass

import torch
from torch.nn import functional as F

if __package__:
    from scripts import reasoning_rehearsal as r
    from scripts import reasoning_rehearsal_model as model
else:
    import reasoning_rehearsal as r
    import reasoning_rehearsal_model as model

check = r.check
prior = model.prior


def code(start, stop, span):
    return span * start + stop - start - 1


def annotate(label, t, plan):
    config = plan["features"]
    span = config["max_span"]
    words = [[0, -1, 0, 0, 0] for _ in range(config["max_words"])]
    for cue, role, active, a, b, c, d in label["evidence"][t]:
        for i in range(a, b):
            words[i] = [1, cue, 2 * cue - 1, 1 - active, 1 + cue]
        for i in range(c, d):
            words[i] = [2, cue, 0, 1 - active, 3 + role]
    ops = []
    for slot, (op, role, start, stop) in enumerate(label["edits"][t]):
        if op == "replace" and slot >= 2:
            for i in range(start, stop):
                words[i] = [3 + role, -1, 0, 0, 5 + role]
        ops.append([r.OPS.index(op), role if role >= 0 else -100,
                    code(start, stop, span) if op == "replace" else -100])
    authority = plan["design"]["labels"]["authorization"].index(label["authority"][t])
    return ops, words, authority


@dataclass(frozen=True)
class Truth:
    edit: torch.Tensor
    tokens: torch.Tensor
    authority: torch.Tensor
    intent: torch.Tensor
    direction: torch.Tensor
    final: torch.Tensor
    direct: torch.Tensor
    answer: torch.Tensor


def targets(rows, labels, order, plan, device):
    turns = {}
    intent, direction, final, direct, answer = [], [], [], [], []
    cfg = plan["features"]
    stride = cfg["max_span"] * cfg["max_words"]
    per_role = stride * cfg["max_turns"]
    for row, label, loc in zip(rows, labels, order, strict=True):
        states = r.supervision(row, label, plan)
        for t, frame in enumerate(loc[:-1]):
            gold = annotate(label, t, plan)
            check(turns.setdefault(frame, gold) == gold, "noncausal_write_label")
        intent.append(r.CURRENT.index(label["current"]))
        direction.append(int(row["ratio"] < 1.) if r.valid_rate(row["ratio"], row["valid"], plan) else -100)
        last = states[-1]
        final.append([[-1, -1, -1] if not x else [x[0], x[1], code(*x[2:], cfg["max_span"])] for x in last])
        addresses = []
        for j in range(4):
            item = last[j]
            if j < 2 and item:
                item = last[item[0] + 2]
            if item:
                role, t, a, b = item
                addresses.append(role * per_role + t * stride + code(a, b, cfg["max_span"]))
            else:
                addresses.append(2 * per_role)
        direct.append(addresses)
        target = label["expected"]
        if target["route"] == "abstain":
            answer.append([-1, -1])
        else:
            answer.append([direction[-1] if target["route"] == "conditional" else -1, target["role"]])
    fill = next(iter(turns.values()))
    contiguous = [turns.get(i, fill) for i in range(max(turns) + 1)]
    return Truth(*(torch.tensor(x, device=device, dtype=torch.long)
                   for x in (*zip(*contiguous, strict=True), intent, direction, final, direct, answer)))


def ce(logits, target):
    return F.cross_entropy(logits.flatten(0, -2), target.reshape(-1))


def picked(scores, index):
    return scores.gather(-1, index.clamp_min(0).unsqueeze(-1)).squeeze(-1)


def belief(writing, batch, answer, destination=None):
    hist, visible = batch.history, batch.present
    edit = writing.edit[hist].softmax(-1)
    keep = torch.where(visible[..., None], edit[..., 0], 1.)
    replace = edit[..., 3] * visible[..., None]
    alive = torch.ones_like(keep[:, 0])
    survival = []
    for j in reversed(range(keep.size(1))):
        survival.append(alive)
        alive = alive * keep[:, j]
    mass = (replace * torch.stack(survival[::-1], 1)).transpose(1, 2)
    loc = answer[:, :, 1].clamp_min(0)
    row = torch.arange(len(hist), device=hist.device)[:, None]
    slot = torch.arange(4, device=hist.device)[None]
    origin = hist[row, loc]
    sources = writing.source.softmax(-1)
    span = picked(sources[origin, slot], answer[:, :, 2])
    roles = writing.destinations.softmax(-1) if destination is None else destination
    role = picked(roles[origin[:, :2], slot[:, :2]], answer[:, :2, 0])
    assigned = torch.cat((role, torch.ones_like(role)), 1)
    written = picked(mass, loc) * span * assigned
    absent = 1. - mass.sum(-1)
    if destination is not None:
        unknown = (1. - roles.sum(-1))[hist].transpose(1, 2)
        absent = absent + F.pad((unknown * mass[:, :2]).sum(-1), (0, 2))
    return torch.where(answer[:, :, 1] >= 0, written, absent).clamp(1e-12, 1.)


def read_loss(posterior, address, intent, cue):
    branch, requested = address.unbind(-1)
    role = requested.clamp_min(0)
    condition = picked(posterior[:, :2], branch)
    values = picked(posterior[:, 2:], role)
    required = torch.where(branch >= 0, condition * cue, 1.)
    active = requested >= 0
    joint = (intent * required * values).clamp_min(1e-12)
    return -posterior.log().mean() - (joint.log() * active).sum() / active.sum().clamp_min(1)


def objective(heads, bank, batch, gold, indices, cfg):
    current, pace = heads.query(bank.take(batch.current), batch.log_rate)
    intent, cue = gold.intent[indices], gold.direction[indices]
    terms = {"intent": ce(current, intent), "cue": ce(pace, cue)}
    request = picked(current.softmax(-1), intent).detach()
    aligned = picked(pace.softmax(-1), cue).detach()
    frames = batch.source
    features = bank.take(frames)
    op, role, location = gold.edit[frames].unbind(-1)
    token = gold.tokens[frames]
    mask = features.mask
    condition = (token[..., 0] == 1) & mask
    paired = (token[:, :, None, 1] == token[:, None, :, 1]) & (token[:, None, :, 0] == 2)
    edges = paired.float() / paired.sum(-1, keepdim=True).clamp_min(1)
    final = gold.final[indices]
    chosen = gold.answer[indices]

    def writer_loss(output):
        relation = -(output.edge.log_softmax(-1) * edges * condition[..., None]).sum() / condition.sum().clamp_min(1)
        tags = ce(output.tags, token[..., 4].masked_fill(~mask, -100))
        auth = ce(output.authority, gold.authority[frames])
        state = belief(output, batch, final)
        return (cfg["per_turn_weight"] * (ce(output.edit, op) + ce(output.destinations, role[:, :2]))
                + cfg["source_weight"] * ce(output.source, location)
                + cfg["auxiliary_weight"] * (tags + relation + auth)
                + cfg["joint_weight"] * read_loss(state, chosen, request, aligned))

    output = heads.writer(features)
    terms["edits"] = writer_loss(output)
    terms["lexical"] = writer_loss(heads.isolated(features, True))
    oracle = role[:, :2].masked_fill(role[:, :2] < 0, 2)
    structural = {f"{x}_weight": 1. for x in ("role", "polarity", "negation", "edge")}
    detached = model.Writing(*(x.detach() for x in vars(output).values()))
    for name in ("links", "unlinked"):
        prediction, aux = getattr(heads, name)(features, name)
        posterior = belief(detached, batch, final, prediction.softmax(-1)[..., :2])
        terms[name] = (cfg["per_turn_weight"] * ce(prediction, oracle)
                       + cfg["joint_weight"] * read_loss(posterior, chosen, request, aligned)
                       + cfg["auxiliary_weight"] * prior.auxiliary(aux, token[..., :4], mask, structural))
    points = heads.pointer(detached.hidden, mask, batch.history, batch.present)
    direct = gold.direct[indices]
    selected = torch.where(chosen[:, 0] >= 0, chosen[:, 0], chosen[:, 1] + 2)
    score = picked(points.log_softmax(-1), direct)
    supported = chosen[:, 1] >= 0
    terms["pointer"] = (cfg["source_weight"] * ce(points, direct) -
                        cfg["joint_weight"] * (picked(score, selected) * supported).sum() / supported.sum().clamp_min(1))
    return terms


def fit(bank, rows, keys, order, plan, guard, progress=None):
    cfg = plan["training"]
    device = bank.values.device
    torch.manual_seed(cfg["seed"])
    heads = model.Heads(plan).to(device).train()
    check(max(heads.sizes().values()) <= plan["runtime"]["max_reader_parameters"], "reader_budget")
    gold = targets(rows, keys, order, plan, device)
    groups = list(heads.children())
    optimizer = torch.optim.AdamW(heads.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False)
    rng = random.Random(cfg["seed"])
    worlds = list(range(plan["splits"]["train"]))
    amount, size = cfg["world_batch"], plan["rows_per_world"]
    check(len(rows) == size * len(worlds) and not len(worlds) % amount, "grouped_batch")
    first, last, steps = {}, {}, 0
    model.sync(device)
    begin = time.monotonic()
    for epoch in range(cfg["epochs"]):
        rng.shuffle(worlds)
        losses = []
        for start in range(0, len(worlds), amount):
            guard()
            ids = [w * size + i for w in worlds[start:start + amount] for i in range(size)]
            batch = model.layout([order[i] for i in ids], [rows[i] for i in ids], plan, device)
            optimizer.zero_grad(set_to_none=True)
            terms = objective(heads, bank, batch, gold, ids, cfg)
            sum(terms.values()).backward()
            for group in groups:
                torch.nn.utils.clip_grad_norm_(group.parameters(), cfg["clip"], foreach=False)
            optimizer.step()
            losses.append(torch.stack([loss.detach() for loss in terms.values()]))
            steps += 1
        last = dict(zip(terms, torch.stack(losses).mean(0).tolist(), strict=True))
        check(all(math.isfinite(x) for x in last.values()), "loss")
        if epoch == 0:
            first = last
        if progress is not None:
            progress(epoch + 1, cfg["epochs"], time.monotonic() - begin)
    model.sync(device)
    check(steps == cfg["steps"] and all(bool(p.isfinite().all()) for p in heads.parameters()), "fit")
    return heads.eval().requires_grad_(False), dict(steps=steps, first=first, last=last, parameters=heads.sizes(),
                                                   seconds=time.monotonic() - begin)
