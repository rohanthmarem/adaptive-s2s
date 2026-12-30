import hashlib

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from inkling_duplex.reversal import STOPS, Reversal, _logp, _tied_head

BATCH = 8
EPOCHS = 2
INIT = 296461
ORDER = 296462
SCALE = 128


def route(margins):
    if (
        margins.dtype != np.float32
        or margins.ndim != 2
        or margins.shape[0] != 3
        or not margins.shape[1]
        or not np.isfinite(margins).all()
    ):
        raise ValueError("Expected three ordered finite attention readers")
    return margins.mean(axis=0, dtype=np.float32) > 0


def _lengths(rows, vocab):
    if (
        rows.ndim != 2
        or rows.dtype != np.int64
        or not rows.size
        or rows.min() < -1
        or rows.max() >= vocab
    ):
        raise ValueError("Invalid packed vocabulary")
    lengths = (rows >= 0).sum(1)
    if not lengths.min() or not np.array_equal(
        rows >= 0, np.arange(rows.shape[1]) < lengths[:, None]
    ):
        raise ValueError("Empty or noncontiguous token run")
    return lengths


def loss(lm, prompts, answers, *, stops=STOPS):
    head = _tied_head(lm)
    vocab = len(head.weight)
    eos, pad = stops
    if not 0 <= eos < vocab or not 0 <= pad < vocab or eos == pad:
        raise ValueError("Invalid stop tokens")
    n = len(prompts)
    if answers.ndim != 3 or answers.shape[:2] != (n, 2):
        raise ValueError("Expected two reference replies per prompt")
    replies = answers.reshape(n * 2, -1)
    starts = np.repeat(_lengths(prompts, vocab), 2)
    lengths = _lengths(replies, vocab)
    if (
        lengths.min() < 2
        or not (replies[np.arange(len(replies)), lengths - 1] == eos).all()
        or (replies == eos).sum() != len(replies)
        or (replies == pad).any()
    ):
        raise ValueError("Expected one final assistant stop per target")
    rows = np.full((len(replies), int((starts + lengths).max()) - 1), pad, np.int64)
    for i, (start, size) in enumerate(zip(starts, lengths, strict=True)):
        rows[i, :start] = prompts[i // 2, :start]
        rows[i, start : start + size - 1] = replies[i, : size - 1]
    rr, cc = np.nonzero(replies >= 0)
    device = head.weight.device
    token_ids = torch.from_numpy(rows).to(device)
    labels = torch.from_numpy(replies[rr, cc]).to(device)
    weights = torch.as_tensor(1.0 / lengths[rr], dtype=torch.float32, device=device)
    pos = torch.from_numpy(rr * rows.shape[1] + starts[rr] + cc - 1).to(device)
    embeds = lm.get_input_embeddings()(token_ids)
    hidden = lm.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
    states = hidden.flatten(0, 1).index_select(0, pos)
    values = [
        checkpoint(_logp, head, h, y, use_reentrant=False, preserve_rng_state=False)
        for h, y in zip(states.split(64), labels.split(64), strict=True)
    ]
    return -torch.dot(torch.cat(values), weights) / len(replies)


def fingerprint(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode() + b"\0")
        h.update(value.numpy().astype("<f4", copy=False).tobytes())
    return h.hexdigest()


def restore(lm, state, record):
    adapter = Reversal.restore(lm, state).eval().requires_grad_(False)
    if fingerprint(adapter.export()) != record["final"]:
        raise ValueError("Saved adapter changed")
    return adapter.bind(lm)


def _fit(lm, prompts, targets, orders, stops):
    adapter = Reversal(lm, seed=INIT)
    start = fingerprint(adapter.export())
    model = adapter.bind(lm)
    params = tuple(adapter.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01, foreach=False)
    losses = []
    norms = []
    for order in orders:
        stats = []
        for rows in order.reshape(-1, BATCH):
            optimizer.zero_grad(set_to_none=True)
            ce = loss(model, prompts[rows], targets[rows], stops=stops)
            (ce * SCALE).backward()
            for p in params:
                p.grad.div_(SCALE)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if not (torch.isfinite(ce) & (ce > 0) & (norm > 0)):
                raise FloatingPointError("Invalid teacher objective or gradient")
            stats.append(ce.detach())
            norms.append(norm.detach())
            optimizer.step()
        losses.append(float(torch.stack(stats).mean()))
    optimizer.zero_grad(set_to_none=True)
    state = adapter.export()
    if (
        any(not p.isfinite().all() for p in state.values())
        or fingerprint(state) == start
    ):
        raise FloatingPointError("Invalid fitted weights")
    return state, {
        "initial": start,
        "final": fingerprint(state),
        "order": hashlib.sha256(orders.astype("<i8", copy=False).tobytes()).hexdigest(),
        "parameters": sum(p.numel() for p in params),
        "updates": len(norms),
        "epoch_mean_ce": losses,
        "tokens": int((targets >= 0).sum()) * len(orders),
        "max_grad_norm": float(torch.stack(norms).max()),
    }


def train(lm, plain, hinted, targets, *, stops=STOPS):
    if (
        not len(plain)
        or len(plain) % BATCH
        or plain.shape != hinted.shape
        or len(targets) != len(plain)
    ):
        raise ValueError("Unmatched teacher populations")
    rng = torch.Generator(device="cpu").manual_seed(ORDER)
    orders = np.stack(
        [torch.randperm(len(plain), generator=rng).numpy() for _ in range(EPOCHS)]
    )
    states, records = {}, {}
    for arm, rows in (("plain", plain), ("hinted", hinted)):
        states[arm], records[arm] = _fit(lm, rows, targets, orders, stops)
    return states, records
