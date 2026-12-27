from collections import Counter

import torch
from torch.nn import functional as F

from inkling_duplex.acoustic_generation import _embeddings, _lengths


def decisions(answers, groups, pad, stop):
    sizes = _lengths(answers, pad)
    if (
        groups.ndim != 1
        or groups.numel() != len(answers)
        or groups.dtype not in (torch.int32, torch.int64)
        or answers.dtype not in (torch.int32, torch.int64)
        or pad == stop
        or torch.any(answers < 0)
        or not torch.all((answers == stop).sum(1) == 1)
        or not torch.all(answers.gather(1, (sizes - 1)[:, None]) == stop)
    ):
        raise ValueError("Expected grouped training sequences each terminated by one stop token")
    roots = {}
    counts = Counter(groups.tolist())
    if min(counts.values()) < 2 or max(counts.values()) > 4:
        raise ValueError("Expected two to four readings per phrase")
    paths = []
    for group, tokens, n in zip(groups.tolist(), answers.tolist(), sizes.tolist(), strict=True):
        node = roots.setdefault(group, {})
        path = []
        for token in tokens[:n]:
            path.append(node)
            node = node.setdefault(token, {})
        paths.append(path)
    return torch.tensor(
        [
            [len(node) > 1 for node in path] + [False] * (answers.size(1) - len(path))
            for path in paths
        ],
        device=answers.device,
        dtype=torch.bool,
    )


def weights(answers, forks, pad, amount):
    if (
        not 0 <= amount <= 1
        or forks.dtype != torch.bool
        or forks.shape != answers.shape
        or torch.any(forks & (answers == pad))
    ):
        raise ValueError("Bad token weighting or decision at padding")
    uniform = (answers != pad).float() / _lengths(answers, pad)[:, None]
    counts = forks.sum(1, keepdim=True)
    emphasis = forks.float() / counts.clamp_min(1)
    return torch.where(counts > 0, uniform.lerp(emphasis, amount), uniform)


def vector(lm, prompts, answers, pad, bridge, slots, weight, chunk):
    lengths = _lengths(prompts, pad)
    sizes = _lengths(answers, pad)
    if (
        len(prompts) != len(answers)
        or chunk < 1
        or weight.shape != answers.shape
        or not weight.is_floating_point()
        or not torch.isfinite(weight).all()
        or torch.any(weight < 0)
        or torch.any(weight[answers == pad] != 0)
        or not torch.allclose(weight.sum(1), torch.ones_like(weight[:, 0]))
    ):
        raise ValueError("Expected one normalized distribution per reference")
    inputs = _embeddings(lm, prompts, bridge, slots, False)
    row, index = (answers != pad).nonzero(as_tuple=True)
    previous = (lengths[row] + index - 1).to(inputs.device)
    labels = answers[row, index].to(inputs.device, dtype=torch.long)
    importance = weight[row, index].to(inputs.device, dtype=torch.float32)
    row = row.to(inputs.device)
    end = int((lengths + sizes).max())
    sequence = F.pad(inputs, (0, 0, 0, max(end - inputs.size(1), 0)))[:, :end]
    sequence[row, previous + 1] = lm.get_input_embeddings()(labels)
    hidden = lm.model(inputs_embeds=sequence[:, :-1], use_cache=False).last_hidden_state[
        row, previous
    ]
    head = lm.get_output_embeddings()
    nll = torch.cat(
        [
            F.cross_entropy(head(states).float(), gold, reduction="none")
            for states, gold in zip(hidden.split(chunk), labels.split(chunk), strict=True)
        ]
    )
    if not torch.isfinite(nll).all():
        raise FloatingPointError("Non-finite translation loss")
    return nll.new_zeros(len(lengths)).index_add(0, row, nll * importance)
