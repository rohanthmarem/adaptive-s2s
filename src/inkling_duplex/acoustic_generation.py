import torch
from torch.nn import functional as F


def _lengths(tokens, pad):
    if (
        tokens.ndim != 2 or not len(tokens) or tokens.shape[1] == 0
        or torch.any(tokens[:, 0] == pad)
        or torch.any((tokens[:, :-1] == pad) & (tokens[:, 1:] != pad))
    ):
        raise ValueError("Expected nonempty right-padded sequences")
    return (tokens != pad).sum(1)


def _embeddings(lm, ids, bridge, slots, zero):
    emb = lm.get_input_embeddings()
    ids = ids.to(emb.weight.device, dtype=torch.long)
    x = emb(ids)
    if bridge is None:
        if slots is not None or zero:
            raise ValueError("Acoustic conditioning requires a bridge")
        return x
    if slots is None or slots.size(0) != len(ids):
        raise ValueError("Audio prefix missing or out of order")
    return bridge.inject(ids, x, slots.to(x.device), zero)


def sequence_log_probabilities(
    lm, prompts, answers, pad, bridge=None, slots=None, zero=False, chunk=96
):
    lengths = _lengths(prompts, pad)
    sizes = _lengths(answers, pad)
    if len(prompts) != len(answers) or chunk < 1:
        raise ValueError("An answer and positive chunk size are required")
    x = _embeddings(lm, prompts, bridge, slots, zero)
    index, offset = (answers != pad).nonzero(as_tuple=True)
    previous = (lengths[index] + offset - 1).to(x.device)
    targets = answers[index, offset].to(x.device, dtype=torch.long)
    index = index.to(x.device)
    extent = int((lengths + sizes).max())
    room = max(0, extent - x.shape[1])
    sequence = F.pad(x, (0, 0, 0, room))[:, :extent]
    sequence[index, previous + 1] = lm.get_input_embeddings()(targets)
    hidden = lm.model(inputs_embeds=sequence[:, :-1], use_cache=False).last_hidden_state
    rows = hidden[index, previous]
    head = lm.get_output_embeddings()
    losses = torch.cat([
        F.cross_entropy(head(states).float(), labels, reduction="none")
        for states, labels in zip(rows.split(chunk), targets.split(chunk), strict=True)
    ])
    if not torch.isfinite(losses).all():
        raise FloatingPointError("Non-finite reference loss")
    totals = torch.zeros(len(x), dtype=losses.dtype, device=x.device)
    return -totals.index_add(0, index, losses) / sizes.to(x.device)


def autoregressive_loss(lm, prompts, answers, pad, bridge, slots, chunk=96):
    return -sequence_log_probabilities(
        lm, prompts, answers, pad, bridge, slots, chunk=chunk
    ).mean()


@torch.no_grad()
def greedy_tokens(lm, prompts, pad, stops, limit, bridge=None, slots=None, zero=False):
    if limit < 1 or not stops or torch.any(_lengths(prompts, pad) != prompts.shape[1]):
        raise ValueError("Use unpadded prompts of equal length and a bounded stop policy")
    x = _embeddings(lm, prompts, bridge, slots, zero)
    generated = torch.full((len(x), limit), pad, dtype=torch.long, device=x.device)
    lengths = torch.full((len(x),), limit, dtype=torch.long, device=x.device)
    done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    stops = torch.tensor(stops, device=x.device)
    cache = None
    for step in range(limit):
        out = lm.model(inputs_embeds=x, use_cache=True, cache=cache)
        cache = out.cache
        if cache is None:
            raise RuntimeError("Language model did not supply an incremental cache")
        logits = lm.get_output_embeddings()(out.last_hidden_state[:, -1])
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite greedy token scores")
        token = logits.argmax(-1)
        generated[:, step] = torch.where(done, pad, token)
        stop = (token[:, None] == stops).any(1)
        lengths.masked_fill_(stop & ~done, step + 1)
        done |= stop
        if done.all():
            break
        x = lm.get_input_embeddings()(token[:, None])
    return generated, lengths
