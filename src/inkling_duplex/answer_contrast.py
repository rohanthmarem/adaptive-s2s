import torch
from torch.nn import functional as F

from inkling_duplex.acoustic_generation import _lengths


def assignment(count, epoch, randomized):
    if count < 1 or epoch < 1 or (randomized and count % 2):
        raise ValueError("Invalid pair count or epoch")
    pairs = torch.arange(2 * count).reshape(count, 2)
    if randomized:
        order = torch.randperm(count, generator=torch.Generator().manual_seed(9091 + epoch))
        swap = order[: count // 2]
        pairs[swap] = pairs[swap].flip(1)
    return pairs


def paired_scores(lm, prompts, replies, pad, stop, *, chunk):
    if (
        lm.training
        or chunk < 1
        or stop == pad
        or prompts.ndim != 2
        or replies.ndim != 2
        or len(prompts) % 2
        or len(prompts) != len(replies)
        or any(t.device.type != "cpu" or t.dtype != torch.long for t in (prompts, replies))
    ):
        raise ValueError("Expected matched CPU token pairs and a frozen decoder")
    lengths = _lengths(prompts, pad)
    sizes = _lengths(replies, pad)
    n = len(prompts)
    rows = torch.arange(n)
    mismatch = replies != replies[rows ^ 1]
    if (
        not mismatch.any(1).all()
        or (sizes < 2).any()
        or not (replies[rows, sizes - 1] == stop).all()
        or not ((replies == stop).sum(1) == 1).all()
    ):
        raise ValueError("Expected distinct replies with exactly one terminal stop")
    split = mismatch.to(torch.long).argmax(1)
    if (split >= sizes).any():
        raise ValueError("No common causal comparison")
    candidates = torch.stack((rows, rows ^ 1), dim=1).flatten()
    answers = replies[candidates]
    prompt_lengths = lengths.repeat_interleave(2)
    sizes = sizes[candidates]
    extent = int((prompt_lengths + sizes).max())
    packed = F.pad(prompts, (0, max(0, extent - prompts.shape[1])))[:, :extent].repeat_interleave(
        2, 0
    )
    idx, offset = (answers != pad).nonzero(as_tuple=True)
    position = prompt_lengths[idx] + offset
    labels = answers[idx, offset]
    packed[idx, position] = labels
    embed = lm.get_input_embeddings()
    x = embed(packed[:, :-1].to(embed.weight.device))
    hidden = lm.model(inputs_embeds=x, use_cache=False).last_hidden_state
    h = hidden[idx.to(x.device), (position - 1).to(x.device)]
    first = sizes.cumsum(0) - sizes
    decision = first[::2] + split
    foil = replies[rows ^ 1, split]
    head = lm.get_output_embeddings()
    ce = []
    diffs = []
    start = 0
    for states in h.split(chunk):
        logits = head(states).float()
        end = start + len(states)
        ce.append(F.cross_entropy(logits, labels[start:end].to(x.device), reduction="none"))
        use = torch.where((decision >= start) & (decision < end))[0]
        if len(use):
            where = decision[use]
            local = (where - start).to(x.device)
            diffs.append(
                logits[local, labels[where].to(x.device)] - logits[local, foil[use].to(x.device)]
            )
        start = end
    nll = torch.cat(ce)
    gap = torch.cat(diffs)
    if not torch.isfinite(nll).all() or not torch.isfinite(gap).all() or gap.shape != (n,):
        raise FloatingPointError("Invalid answer scores")
    total = nll.new_zeros(n * 2).index_add(0, idx.to(x.device), nll)
    return (-total / sizes.to(x.device)).reshape(n, 2), gap


def objective(scores, gap, arm, beta, nll_weight):
    if (
        scores.ndim != 2
        or scores.shape != (len(gap), 2)
        or gap.ndim != 1
        or beta <= 0
        or nll_weight <= 0
    ):
        raise ValueError("Invalid action scores or coefficients")
    positive = -scores[:, 0] * nll_weight
    if arm == "ce":
        return positive
    if arm == "whole":
        margin = scores[:, 0] - scores[:, 1]
    elif arm in ("token", "shuffled"):
        margin = gap
    else:
        raise ValueError("Unknown action objective")
    return positive + F.softplus(-beta * margin) / beta
