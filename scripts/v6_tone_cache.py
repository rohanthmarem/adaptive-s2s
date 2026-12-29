from dataclasses import dataclass

import torch
from torch.nn import functional as F

from inkling_duplex import tone_readout as tone


def tied(lm):
    head = lm.get_output_embeddings()
    weight = lm.get_input_embeddings().weight
    if (
        weight.ndim != 2
        or weight.dtype != torch.float16
        or head.weight is not weight
        or getattr(head, "bias", None) is not None
        or any(layer.training for layer in lm.modules())
        or any(p.requires_grad for p in lm.parameters())
    ):
        raise ValueError("Expected a frozen decoder with tied half-precision embeddings")
    return head


def lengths(tokens, vocab):
    if (
        tokens.dtype != torch.long
        or not tokens.numel()
        or tokens.device.type != "cpu"
        or tokens.min() < -1
        or tokens.max() >= vocab
        or (tokens[..., 0] < 0).any()
        or ((tokens[..., 1:] >= 0) & (tokens[..., :-1] < 0)).any()
    ):
        raise ValueError("Expected nonempty right-padded lexical sequences")
    return (tokens >= 0).sum(-1)


def check(prompts, targets, support, vocab, pad, batch, chunk):
    if (
        prompts.ndim != 2
        or targets.ndim != 3
        or targets.shape[:2] != (len(prompts), 4)
        or support.ndim != 1
        or support.dtype != torch.long
        or support.device.type != "cpu"
        or not 0 < len(support) < vocab
        or support.min() < 0
        or support.max() >= vocab
        or support.unique().numel() != len(support)
        or type(pad) is not int
        or not 0 <= pad < vocab
        or type(batch) is not int
        or type(chunk) is not int
        or min(batch, chunk) < 1
    ):
        raise ValueError("Malformed prompts, support, batch or targets")
    return lengths(prompts, vocab), lengths(targets, vocab)


def inputs(prompts, targets, pad, prompt_lengths, reply_lengths):
    start = prompt_lengths.repeat_interleave(4)
    stop = start + reply_lengths.flatten() - 1
    cols = torch.arange(int(stop.max()))[None]
    q = prompts.repeat_interleave(4, dim=0)
    prefix = q.index_select(1, cols[0].clamp_max(q.shape[1] - 1))
    reply = targets.flatten(0, 1)
    previous = reply.gather(1, (cols - start[:, None]).clamp(0, reply.shape[1] - 1))
    sequence = torch.where(cols < start[:, None], prefix, previous)
    active = cols < stop[:, None]
    return sequence.masked_fill(~active, pad), active & (cols >= start[:, None] - 1), stop


@dataclass(frozen=True)
class Bank:
    hidden: torch.Tensor
    base: torch.Tensor
    complement: torch.Tensor
    gold: torch.Tensor
    positions: torch.Tensor
    baseline: torch.Tensor
    offsets: torch.Tensor
    max_error: float

    def validate(self):
        n = len(self.hidden)
        if (
            self.hidden.ndim != 2
            or self.base.ndim != 2
            or self.hidden.dtype != torch.float16
            or self.base.dtype != torch.float16
            or self.offsets.ndim != 3
            or self.offsets.shape[1] != 4
            or any(
                v.shape != (n,) for v in (self.gold, self.complement, self.positions, self.baseline)
            )
            or self.base.shape[0] != n
            or self.positions.dtype != torch.long
            or self.offsets.dtype != torch.long
            or self.positions.min() < -1
            or self.positions.max() >= self.base.size(1)
            or not torch.equal(
                self.offsets[self.offsets >= 0], torch.arange(n, device=self.hidden.device)
            )
            or (self.offsets[:, :, 0] < 0).any()
            or self.offsets.min() < -1
            or not 0 <= self.max_error <= 1e-4
        ):
            raise ValueError("Invalid teacher cache")
        for array in (self.hidden, self.base, self.gold, self.complement, self.baseline):
            if array.requires_grad or any(not torch.isfinite(a).all() for a in array.split(8192)):
                raise ValueError("Malformed or nonfinite teacher values")

    def tokens(self, layer, queries):
        if (
            queries.dtype != torch.long
            or queries.ndim != 1
            or not queries.numel()
            or queries.device != self.offsets.device
        ):
            raise ValueError("Expected one index per group")
        layout = self.offsets.index_select(0, queries)
        rows = layout[layout >= 0]
        if layer is None:
            lp = self.baseline.index_select(0, rows)[:, None].expand(-1, 4)
        else:
            delta = layer(self.hidden.index_select(0, rows))
            lp = tone.logp(
                delta,
                *(
                    x.index_select(0, rows)
                    for x in (self.base, self.complement, self.gold, self.positions)
                ),
            )
        valid = layout >= 0
        lookup = valid.flatten().long().cumsum(0) - 1
        aligned = F.pad(lp, (0, 0, 0, 1)).index_select(
            0, lookup.masked_fill(~valid.flatten(), len(lp))
        )
        return aligned.view(*layout.shape, 4).permute(0, 3, 1, 2)

    def scores(self, layer, queries):
        lengths = (self.offsets.index_select(0, queries) >= 0).sum(-1)
        return self.tokens(layer, queries).sum(-1) / lengths[:, None]


@torch.no_grad()
def build(lm, prompts, targets, support, *, pad, batch, chunk):
    head = tied(lm)
    vocab, width = head.weight.shape
    device = head.weight.device
    p, y = check(prompts, targets, support, vocab, pad, batch, chunk)
    sequence, active, stop = inputs(prompts, targets, pad, p, y)
    valid = targets >= 0
    offsets = torch.full_like(targets, -1)
    labels = targets[valid].to(device)
    n = len(labels)
    offsets[valid] = torch.arange(n)
    hidden = head.weight.new_empty((n, width))
    write = 0
    for i in range(0, len(sequence), batch):
        end = int(stop[i : i + batch].max())
        ids = sequence[i : i + batch, :end].to(device)
        mask = active[i : i + batch, :end].to(device)
        embeds = lm.get_input_embeddings()(ids)
        output = lm.model(inputs_embeds=embeds, use_cache=False)
        states = output.last_hidden_state[mask]
        if states.dtype != hidden.dtype:
            raise ValueError("Unexpected hidden state type")
        hidden[write : write + len(states)] = states
        write += len(states)
    if write != n:
        raise ValueError("Missing scored positions")
    chosen = support.to(device)
    ids = chosen.new_full((vocab,), -1)
    ids[chosen] = torch.arange(len(chosen), device=device)
    positions = ids[labels]
    base = hidden.new_empty(n, len(chosen))
    complement, gold, baseline = torch.empty((3, n), device=device, dtype=torch.float32)
    errors = []
    for i in range(0, n, chunk):
        section = slice(i, i + chunk)
        logits = head(hidden[section])
        target = labels[section, None]
        base[section] = logits.index_select(1, chosen)
        gold[section] = logits.gather(1, target).flatten()
        full = logits.float()
        baseline[section] = F.log_softmax(full, dim=-1).gather(1, target).flatten()
        full.index_fill_(1, chosen, -torch.inf)
        complement[section] = full.logsumexp(1)
        bypass = full.new_zeros(len(logits), 4, len(chosen))
        check_lp = tone.logp(
            bypass, base[section], complement[section], gold[section], positions[section]
        )
        errors.append((check_lp - baseline[section, None]).abs().amax())
        del logits, full
    result = Bank(
        hidden,
        base,
        complement,
        gold,
        positions,
        baseline,
        offsets.to(device),
        float(torch.stack(errors).max()),
    )
    result.validate()
    return result


def relative_error(a, b):
    return float(
        ((a.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1).clamp_min(1e-8)).max()
    )


@torch.no_grad()
def fidelity(lm, prompt, answers, bound):
    head = tied(lm)
    embed = lm.get_input_embeddings()
    device = head.weight.device
    p = int(lengths(prompt[None], head.weight.shape[0])[0])
    y = lengths(answers, head.weight.shape[0])
    if len(answers) != 4 or int(y.min()) < 2 or not 0 < bound <= 0.02:
        raise ValueError("Need four nonempty replies and a bounded tolerance")
    q = prompt[None, :p].expand(4, -1).to(device)
    full = lm.model(inputs_embeds=embed(q), use_cache=False).last_hidden_state
    prefix = lm.model(inputs_embeds=embed(q[:, :-1]), use_cache=True)
    if prefix.cache is None:
        raise ValueError("Missing prefix cache")
    tail = lm.model(inputs_embeds=embed(q[:, -1:]), use_cache=True, cache=prefix.cache)
    if tail.cache is None:
        raise ValueError("Missing increment")
    together = torch.cat((q, answers[:, : int(y.min()) - 1].to(device)), 1)
    extended = lm.model(inputs_embeds=embed(together), use_cache=False).last_hidden_state
    a, b = full[:, -1], tail.last_hidden_state[:, -1]
    same = torch.equal(head(a).argmax(-1), head(b).argmax(-1))
    errors = {"incremental": relative_error(b, a), "suffix": relative_error(extended[:, :p], full)}
    if not same or not all(0 <= v <= bound for v in errors.values()):
        raise ValueError(f"Frozen prompt parity failed {same} {errors}")
    return errors | {"first_token_match": same}
