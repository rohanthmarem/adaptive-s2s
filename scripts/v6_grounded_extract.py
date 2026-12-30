import numpy as np
import torch

FIELDS = {"ids", "prior", "current", "cue"}
GROUP = 16
TAP = 20


def separate(table, count=4096):
    if set(table) != FIELDS | {"target", "shuffled"}:
        raise ValueError("Training rows or control labels missing")
    truth, control = table["target"], table["shuffled"]
    if any(
        x.dtype != np.bool_ or x.shape != (count,) or int(x.sum()) * 2 != count
        for x in (truth, control)
    ):
        raise ValueError("Expected balanced action labels")
    if len(table["ids"]) != count or np.array_equal(truth, control):
        raise ValueError("Invalid training population or polarity intervention")
    return {k: table[k] for k in FIELDS}, truth, control


def validate(table, vocab):
    if set(table) != FIELDS or any(type(v) is not np.ndarray for v in table.values()):
        raise ValueError("Expected blind token IDs, two role masks and observed delivery")
    ids = table["ids"]
    if (
        ids.dtype != np.int64
        or ids.ndim != 2
        or not ids.size
        or ids.shape[1] > 192
        or np.min(ids) < -1
        or np.max(ids) >= vocab
    ):
        raise ValueError("Invalid vocabulary or length")
    cue = table["cue"]
    if cue.dtype != np.int64 or cue.shape != (len(ids),) or cue.min() < 0 or cue.max() > 2:
        raise ValueError("Invalid cue")
    indices = np.arange(ids.shape[1])
    sizes = (ids >= 0).sum(axis=1)
    if not np.array_equal(ids >= 0, indices < sizes[:, None]):
        raise ValueError("Require right padding")
    last = np.full(len(ids), -1)
    for name in ("prior", "current"):
        mask = table[name]
        if (
            mask.dtype != np.bool_
            or mask.shape != ids.shape
            or np.any(mask & (ids < 0))
            or not mask.any(1).all()
        ):
            raise ValueError("Expected two nonempty user spans")
        start = mask.argmax(1)
        end = ids.shape[1] - mask[:, ::-1].argmax(1)
        if np.any(start <= last) or np.any(mask.sum(1) != end - start):
            raise ValueError("Spans must be contiguous, ordered and separated")
        last = end - 1
    return sizes


def groups(sizes):
    for length in np.unique(sizes):
        rows = np.flatnonzero(sizes == length)
        for begin in range(0, len(rows), GROUP):
            yield int(length), rows[begin : begin + GROUP]


def _forward(model, ids, tokens, capture):
    captured = []

    def tap(module, inputs, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError("Expected a single decoder state tensor")
        captured.append(output.detach().clone())

    if capture:
        handle = model.model.layers[TAP - 1].register_forward_hook(tap)
    try:
        x = model.get_input_embeddings()(ids)
        end = model.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1]
        if capture and (
            len(captured) != 1 or captured[0].shape != x.shape or captured[0].dtype != torch.float16
        ):
            raise ValueError("Missing or repeated decoder tap")
        head = model.get_output_embeddings()
        logits = torch.nn.functional.linear(end, head.weight)
        if logits.dtype != torch.float16:
            raise ValueError("Expected frozen FP16 vocabulary projection")
        direct, ask = logits.index_select(1, tokens).float().unbind(1)
        return ask - direct, captured[0] if capture else None
    finally:
        if capture:
            handle.remove()


@torch.no_grad()
def collect(model, table, action, *, hidden=True):
    head = model.get_output_embeddings()
    vocab, width = head.weight.shape
    device = head.weight.device
    if (
        model.training
        or head.weight.dtype != torch.float16
        or getattr(head, "bias", None) is not None
        or any(p.requires_grad for p in model.parameters())
        or not isinstance(action, (tuple, list))
        or len(action) != 2
        or any(type(v) is not int or not 0 <= v < vocab for v in action)
        or action[0] == action[1]
    ):
        raise ValueError("Expected frozen network and distinct action tokens")
    sizes = validate(table, vocab)
    ids = torch.from_numpy(table["ids"]).to(device)
    action = torch.tensor(action, dtype=torch.long, device=device)
    scores = torch.empty(len(sizes), dtype=torch.float32, device=device)
    representations = ids.new_zeros((*ids.shape, width), dtype=torch.float16) if hidden else None
    for block, (length, rows) in enumerate(groups(sizes)):
        indices = torch.as_tensor(rows, device=device)
        group = ids.index_select(0, indices)[:, :length].contiguous()
        delta, tap = _forward(model, group, action, hidden)
        if block == 0:
            repeat, copy = _forward(model, group, action, hidden)
            if not torch.equal(delta, repeat) or (hidden and not torch.equal(tap, copy)):
                raise ValueError("First batch replay diverged")
        scores.index_copy_(0, indices, delta)
        if hidden:
            representations[:, :length].index_copy_(0, indices, tap)
    if not scores.isfinite().all():
        raise ValueError("Invalid action score")
    features = None
    if hidden:
        features = {k: torch.from_numpy(table[k]).to(device) for k in ("cue", "prior", "current")}
        features.update(hidden=representations, lengths=torch.from_numpy(sizes).to(device))
    return features, scores.cpu().numpy()[None]
