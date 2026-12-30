from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_data as data
from scripts import v6_grounded_step_encoder as features
from scripts import v6_span_reply_lattice as lattice


SEED = 84017
EPOCHS = 8
HIDDEN = 64
MASK = -1e6


def cpu():
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


@dataclass(frozen=True)
class Scores:
    tokens: torch.Tensor
    modes: torch.Tensor
    sentences: torch.Tensor
    actions: torch.Tensor


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(step.FEATURES, HIDDEN)
        self.context = nn.Linear(3 * HIDDEN, HIDDEN)
        self.norm = nn.LayerNorm(HIDDEN)
        self.attend = nn.Linear(HIDDEN, 2)
        self.path = nn.Linear(HIDDEN, 6)
        self.document = nn.Linear(HIDDEN, 4)
        self.choice = nn.Sequential(nn.Linear(3 * HIDDEN, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 1))
        self.action = nn.Linear(HIDDEN, 2)

    def forward(self, x, owners, valid, count):
        active = valid[..., None]
        h = torch.tanh(self.project(x)) * active
        padded = F.pad(h, (0, 0, 1, 1))
        neighborhood = torch.cat((padded[:, :-2], h, padded[:, 2:]), dim=-1)
        h = self.norm(h + F.gelu(self.context(neighborhood))) * active
        pool, select = self.attend(h).unbind(dim=-1)
        weights = pool.masked_fill(~valid, MASK).softmax(dim=-1)
        summary = torch.bmm(weights[:, None], h).squeeze(1)
        membership = owners[:, None] == torch.arange(count)[None, :, None]
        local = select[:, None].expand_as(membership).masked_fill(~membership, MASK).softmax(dim=-1) * membership
        region = torch.bmm(local, h)
        whole = summary[:, None].expand_as(region)
        choice = self.choice(torch.cat((region, whole, region * whole), dim=-1)).squeeze(-1)
        choice = choice.masked_fill(~membership.any(-1), MASK)
        document = self.document(summary)
        return Scores(
            self.path(h), document[:, :3], torch.cat((document[:, 3:], choice), dim=1), self.action(region),
        )


def tensors(views, rows):
    size = len(views)
    width = max(len(v.words) for v in views)
    inputs = np.zeros((size, width, step.FEATURES), np.float32)
    owners = np.full((size, width), -1, np.int64)
    valid = np.zeros((size, width), bool)
    for i, (layout, matrix) in enumerate(zip(views, rows, strict=True)):
        n = len(layout.words)
        if matrix.shape != (n, step.FEATURES) or matrix.dtype != features.STORAGE or not np.isfinite(matrix).all():
            raise ValueError("Unexpected sequence features")
        inputs[i, :n] = matrix
        owners[i, :n] = layout.sentence
        valid[i, :n] = True
    return torch.from_numpy(inputs), torch.from_numpy(owners), torch.from_numpy(valid), max(v.size for v in views)


def _path_indices(paths, lengths):
    indices = []
    for path, length in zip(paths, lengths, strict=True):
        segments = lattice.segments(path, length)
        if not segments:
            indices.append((0, 0, 0, 0, 0))
        elif len(segments) == 1:
            start, width, _ = segments[0]
            indices.append((1, start, width - 1, 0, 0))
        else:
            (_, before, _), (cut, gap, _), (_, after, _) = segments
            indices.append((2, cut, gap - 1, before - 1, after - 1))
    return torch.tensor(indices, dtype=torch.long).T.unbind()


def path_loss(tokens, modes, valid, paths):
    n, width, _ = tokens.shape
    lengths = valid.sum(1)
    begin, end, keep, cut, resume, delete = tokens.unbind(-1)
    start = torch.arange(width)[:, None]
    sizes = torch.arange(1, 1 + step.LIMIT)
    stop = start + sizes
    last = (stop - 1).clamp_max(width - 1)
    legal = stop <= lengths[:, None, None]

    def subtotal(value):
        prefix = F.pad(value.cumsum(1), (1, 0))
        return prefix[:, last + 1] - prefix[:, :-1, None]

    inside = subtotal(keep)
    left = begin[:, :, None] + inside
    right = (inside + end[:, last]).masked_fill(~legal, MASK)
    entire = (left + end[:, last] + modes[:, 1, None, None]).masked_fill(~legal, MASK)
    gap = cut[:, :, None] + subtotal(delete) + resume[:, last] + modes[:, 2, None, None]
    before = start - sizes
    a = left[:, before.clamp_min(0), sizes - 1].masked_fill(before < 0, MASK)
    b = F.pad(right, (0, 0, 0, 1), value=MASK)
    following = stop.clamp_max(width)
    middle = (start > 0) & (stop < lengths[:, None, None])
    summed = gap + a.logsumexp(2)[..., None] + b.logsumexp(2)[:, following]
    folded = summed.masked_fill(~middle, MASK)
    normalizer = torch.cat((modes[:, :1], entire.flatten(1), folded.flatten(1)), dim=1).logsumexp(1)
    row = torch.arange(n)
    kind, pos, size, lidx, ridx = _path_indices(paths, lengths.tolist())
    finish = following[pos, size]
    first, second = a[row, pos], b[row, finish]
    split = gap[row, pos, size] + first[row, lidx] + second[row, ridx]
    correct = torch.where(kind == 2, split, torch.where(kind == 1, entire[row, pos, size], modes[:, 0]))
    best = gap + a.amax(2)[..., None] + b.amax(2)[:, following]
    best = best.masked_fill(~middle, MASK)
    nonempty = torch.maximum(entire.amax((1, 2)), best.amax((1, 2)))
    other_left = first.masked_fill(sizes[None] == lidx[:, None] + 1, MASK).amax(1)
    other_right = second.masked_fill(sizes[None] == ridx[:, None] + 1, MASK).amax(1)
    runner_up = gap[row, pos, size] + torch.maximum(
        other_left + second.amax(1), first.amax(1) + other_right,
    )
    rival = torch.cat((modes[:, :1], entire.flatten(1), best.flatten(1)), dim=1)
    column = torch.where(kind == 0, 0, 1 + ((kind - 1) * width + pos) * step.LIMIT + size)
    replacement = torch.where(kind == 2, runner_up, MASK)
    hardest = rival.scatter(1, column[:, None], replacement[:, None]).amax(1)
    return normalizer - correct, F.relu(1 + hardest - correct), nonempty - modes[:, 0]


def policy_loss(scores, targets):
    cols = torch.as_tensor(targets, dtype=torch.long) + 1
    chosen = scores.gather(1, cols[:, None]).squeeze(1)
    rival = scores.scatter(1, cols[:, None], MASK).amax(1)
    return scores.logsumexp(dim=1) - chosen, F.relu(1 + rival - chosen), scores[:, 1:].amax(1) - scores[:, 0]


def change_loss(paths, logits, labels):
    if len(paths) % data.GROUP or len(logits) * 5 != len(paths) * 4:
        raise ValueError("Broken counterfactual training block")
    facts = paths.view(-1, data.GROUP)
    fact_gap = facts[:, (0, 2, 3, 4, 5)] - facts[:, (1, 6, 7, 8, 9)]
    policies = logits.view(-1, 4, logits.shape[-1])
    active = policies[:, :2]
    indices = torch.tensor([label.index for label in labels if label.index is not None]).view(-1, 4)[:, :2]
    if (indices < 0).any() or (indices[:, 0] == indices[:, 1]).any():
        raise ValueError("Expected a support switch between requests")
    chosen = active.gather(-1, indices[..., None] + 1).squeeze(-1)
    competitor = active.gather(-1, indices.flip(1)[..., None] + 1).squeeze(-1)
    null_gap = chosen - active[:, :, 0] - (policies[:, 2:, 1:].amax(-1) - policies[:, 2:, 0])
    return (
        F.relu(2 - fact_gap).mean() + F.relu(2 - null_gap).mean()
        + F.relu(2 - (chosen - competitor).sum(1)).mean()
    ) / 3


def objective(scores, valid, labels, paired):
    losses = []
    fact = [i for i, y in enumerate(labels) if y.path is not None]
    rule = [i for i, y in enumerate(labels) if y.index is not None]
    action = [i for i, y in enumerate(labels) if y.signs is not None]
    if fact:
        likelihood, margin, presence = path_loss(
            scores.tokens[fact], scores.modes[fact], valid[fact], [labels[i].path for i in fact],
        )
        losses.append((likelihood + 0.2 * margin).mean())
    if rule:
        likelihood, margin, _ = policy_loss(scores.sentences[rule], [labels[i].index for i in rule])
        losses.append((likelihood + 0.2 * margin).mean())
    if action:
        index = [labels[i].index for i in action]
        reference = torch.tensor([labels[i].signs for i in action], dtype=torch.float32)
        losses.append(0.25 * F.softplus(-reference * scores.actions[action, index]).mean())
    if paired:
        if len(fact) != len(labels) or not rule:
            raise ValueError("Incomplete paired supervision")
        losses.append(0.25 * change_loss(presence, scores.sentences[rule], labels))
    result = torch.stack(losses).sum()
    if not torch.isfinite(result):
        raise ValueError("Nonfinite P84 loss")
    return result


def batches(rows, rng, *, augmented):
    sources = {}
    for i, row in enumerate(rows):
        if row.source != "added" or augmented:
            sources.setdefault(row.source, []).append(i)
    order = []
    for source, indices in sources.items():
        unit = data.GROUP if source == "added" else 1
        if not indices or len(indices) % unit:
            raise ValueError("Training source contains partial units")
        groups = np.asarray(indices).reshape(-1, unit)
        offsets = rng.permutation(len(groups))
        sequence = groups[offsets].ravel().tolist()
        order.extend(sequence[i:i + features.BATCH] for i in range(0, len(sequence), features.BATCH))
    for j in rng.permutation(len(order)):
        yield order[j]


def arrays(models):
    if set(models) != set(step.HEADS):
        raise ValueError("Missing refit control")
    values = {}
    for arm in step.HEADS:
        if not isinstance(models[arm], Reader):
            raise ValueError("Invalid reader type")
        for name, value in models[arm].state_dict().items():
            array = value.detach().numpy().copy()
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("Invalid reader coefficients")
            values[arm + "." + name] = array
    return values


def restore(values):
    cpu()
    output = {}
    for arm in step.HEADS:
        model = Reader()
        params = {}
        for key, weight in model.state_dict().items():
            value = values.get(arm + "." + key)
            if (
                type(value) is not np.ndarray or value.dtype != np.float32 or value.shape != tuple(weight.shape)
                or not np.isfinite(value).all()
            ):
                raise ValueError("Missing or invalid P84 tensor")
            params[key] = torch.from_numpy(value.copy())
        model.load_state_dict(params, strict=True)
        output[arm] = model.eval()
    if set(arrays(output)) != set(values):
        raise ValueError("Unexpected reader fields")
    return output


def train(rows, views, packed, guard):
    cpu()
    if len(rows) != len(views) or len(rows) != data.SIZE:
        raise ValueError("Incomplete training set")
    permuted, changed = data.permute(rows, views)
    true = tuple(row.label for row in rows)
    reports = {}
    states = {}
    for arm in step.HEADS:
        guard()
        torch.default_generator.manual_seed(SEED)
        rng = np.random.Generator(np.random.PCG64(SEED))
        model = Reader()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01, foreach=False, fused=False)
        labels = permuted if arm == "shuffled_labels" else true
        expected = data.SIZE - (data.SOURCES["added"] if arm == "no_added" else 0)
        report = []
        for _ in range(EPOCHS):
            total, seen, updates = 0.0, 0, 0
            for indices in batches(rows, rng, augmented=arm != "no_added"):
                if updates % 8 == 0:
                    guard()
                batch = tensors([views[i] for i in indices], [packed[i] for i in indices])
                optimizer.zero_grad(set_to_none=True)
                loss = objective(
                    model(*batch), batch[2], [labels[i] for i in indices],
                    arm == "shared" and rows[indices[0]].source == "added",
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                total += loss.detach().item() * len(indices)
                seen += len(indices)
                updates += 1
            if seen != expected:
                raise ValueError("Incomplete epoch")
            report.append({"examples": seen, "updates": updates, "mean_batch_loss_weighted": total / seen})
        reports[arm] = report
        states[arm] = model.eval()
    result = arrays(states)
    if any(not np.array_equal(result[k], v) for k, v in arrays(restore(result)).items()):
        raise ValueError("P84 state roundtrip changed weights")
    return result, {
        "epochs": reports, "shuffled_changed": changed,
        "per_source_changed": {
            source: sum(row.source == source and row.label != y for row, y in zip(rows, permuted, strict=True))
            for source in data.SOURCES
        },
        "parameters_per_head": sum(p.numel() for p in states["shared"].parameters()),
        "torch": str(torch.__version__),
    }


def decisions(layout, scores):
    tokens, modes, rules, actions = (
        value.detach().numpy().astype(np.float64) for value in (
            scores.tokens, scores.modes, scores.sentences, scores.actions,
        )
    )
    n = len(layout.words)
    if (
        modes.shape != (1, 3) or tokens.shape != (1, n, 6)
        or rules.shape != (1, 1 + layout.size) or actions.shape != (1, layout.size, 2)
        or not all(np.isfinite(x).all() for x in (tokens, modes, rules, actions))
    ):
        raise ValueError("Invalid P84 inference outputs")
    choices = lattice.Lattice([n])
    edges = choices.edges(tokens, np.zeros((*choices.shape, 4)))
    forced = modes.copy()
    forced[0, 0] = -np.inf
    path = choices.best(forced, edges)
    pieces = lattice.segments(path, n)
    energy = modes[0, min(2, len(pieces))]
    for pos, size, role in pieces:
        energy += edges[0, pos, size - 1, role]
    margin = float(energy - modes[0, 0])
    winner = choices.best(modes, edges)
    j = int(np.argmax(rules[0, 1:]))
    gap = float(rules[0, j + 1] - rules[0, 0])
    index = j if gap > 0 and np.count_nonzero(rules[0, 1:] == rules[0, j + 1]) == 1 else -1

    def decision(selected, k):
        auxiliary = tuple(map(float, actions[0, k])) if k >= 0 else (0.0, 0.0)
        return step.Decision(selected, k, margin, gap, auxiliary).check(layout)

    return decision(winner, index), decision(path, j)


@torch.inference_mode()
def infer(model, layout, matrix):
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise ValueError("P84 requires one CPU thread")
    return decisions(layout, model(*tensors([layout], [matrix])))
