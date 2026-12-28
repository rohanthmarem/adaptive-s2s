from itertools import combinations

import torch
from torch.nn import functional as F

from inkling_duplex.acoustic_generation import _embeddings, _lengths

if __package__:
    from scripts import v6_contrast_loss as previous
else:
    import v6_contrast_loss as previous


def groups_of(groups):
    if groups.ndim != 1 or not groups.numel() or groups.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one group identifier per recording")
    table = {}
    for i, g in enumerate(groups.tolist()):
        table.setdefault(g, []).append(i)
    if any(not 2 <= len(v) <= 4 for v in table.values()):
        raise ValueError("Expected two to four readings per group")
    return [table[k] for k in sorted(table)]


def batches(groups, seed, group_batch, microbatch):
    rows = groups_of(groups)
    if group_batch < 1 or microbatch < max(map(len, rows)):
        raise ValueError("An entire group must fit in a microbatch")
    permutation = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))
    for pack in permutation.split(group_batch):
        parts = []
        current = []
        for ix in pack.tolist():
            group = rows[ix]
            if len(current) + len(group) > microbatch:
                parts.append(torch.tensor(current))
                current = []
            current.extend(group)
        parts.append(torch.tensor(current))
        yield parts


def pairs(answers, groups, pad, stop):
    previous.decisions(answers, groups, pad, stop)
    result = []
    for indices in groups_of(groups):
        for i, j in combinations(indices, 2):
            positions = (answers[i] != answers[j]).nonzero(as_tuple=True)[0]
            if positions.numel():
                result.append((i, j, positions[0].item()))
    return torch.tensor(result, dtype=torch.long).reshape(-1, 3)


def ranking(logits, answers, edges, index=None):
    if index is None:
        if logits.ndim != 3 or logits.shape[:2] != answers.shape:
            raise ValueError("Missing aligned next-token predictions")
        index = torch.arange(answers.numel()).reshape_as(answers)
        logits = logits.flatten(0, 1)
    if logits.ndim != 2 or index.shape != answers.shape or edges.ndim != 2 or edges.size(1) != 3:
        raise ValueError("Unmatched token coordinates")
    i, j, t = edges.unbind(1)
    first = index[i, t]
    second = index[j, t]
    left = answers[i, t]
    right = answers[j, t]
    if (left == right).any() or (first < 0).any() or (second < 0).any():
        raise ValueError("A decision must involve two scored alternatives")
    same = torch.cat((left, right)).to(logits.device, dtype=torch.long)
    other = torch.cat((right, left)).to(logits.device, dtype=torch.long)
    row = torch.cat((first, second)).to(logits.device)
    local = logits[row, same]
    foil = logits[row, other]
    if logits.dtype in (torch.float16, torch.bfloat16):
        local = local.float()
        foil = foil.float()
    a, b = (local - foil).chunk(2)
    per_pair = F.softplus(-(a + b) / 2)
    owners = torch.cat((i, j)).to(logits.device)
    n = len(answers)
    counts = torch.bincount(owners, minlength=n)
    sums = per_pair.new_zeros(n).index_add(0, owners, per_pair.repeat(2))
    return sums / counts.clamp_min(1), counts > 0


def mix(fork, assignment, active, amount):
    if (
        fork.shape != assignment.shape
        or active.shape != fork.shape
        or active.dtype != torch.bool
        or not 0 <= amount <= 1
    ):
        raise ValueError("Invalid assignment loss mixture")
    return torch.where(active, fork.lerp(assignment, amount), fork)


def vector(lm, prompts, answers, pad, bridge, slots, weight, chunk, edges, amount):
    lengths = _lengths(prompts, pad)
    sizes = _lengths(answers, pad)
    if (
        len(prompts) != len(answers)
        or chunk < 1
        or weight.shape != answers.shape
        or not weight.is_floating_point()
        or not torch.isfinite(weight).all()
        or (weight < 0).any()
        or (weight[answers == pad] != 0).any()
        or not torch.allclose(weight.sum(1), torch.ones_like(weight[:, 0]))
    ):
        raise ValueError("Expected one normalized distribution per reference")
    inputs = _embeddings(lm, prompts, bridge, slots, False)
    owner, column = (answers != pad).nonzero(as_tuple=True)
    lookup = torch.full(answers.shape, -1, dtype=torch.long)
    lookup[owner, column] = torch.arange(len(owner))
    previous_token = (lengths[owner] + column - 1).to(inputs.device)
    labels = answers[owner, column].to(inputs.device, dtype=torch.long)
    mass = weight[owner, column].to(inputs.device, dtype=torch.float32)
    owner = owner.to(inputs.device)
    end = int((lengths + sizes).max())
    sequence = F.pad(inputs, (0, 0, 0, max(end - inputs.size(1), 0)))[:, :end]
    sequence[owner, previous_token + 1] = lm.get_input_embeddings()(labels)
    hidden = lm.model(inputs_embeds=sequence[:, :-1], use_cache=False).last_hidden_state[
        owner, previous_token
    ]
    head = lm.get_output_embeddings()
    blocks = [head(h) for h in hidden.split(chunk)]
    nll = torch.cat(
        [
            F.cross_entropy(scores.float(), gold, reduction="none")
            for scores, gold in zip(blocks, labels.split(chunk), strict=True)
        ]
    )
    fork = nll.new_zeros(len(lengths)).index_add(0, owner, nll * mass)
    loss, active = ranking(torch.cat(blocks), answers, edges, lookup)
    values = mix(fork, loss, active, amount)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite assignment loss")
    return values
