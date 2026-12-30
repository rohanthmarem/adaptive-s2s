from __future__ import annotations

import numpy as np


FIELDS = ("center", "scale", "basis", "anchors", "weights")
MODELS = ("matched", "direct", "permuted_text")


def observations(join, size):
    slots = join["slots"]
    text, audio, labels = (join[k] for k in ("text", "audio", "target"))
    if (
        slots.dtype != np.int64 or slots.ndim != 5 or slots.shape[-2:] != (2, 2)
        or labels.ndim != 1 or labels.dtype != np.bool_ or not len(labels)
        or any(x.dtype != np.int64 or x.shape != labels.shape for x in (text, audio))
        or np.any(slots < -1) or np.any(text < 0) or np.any(text >= size) or np.any(audio < 0)
        or not np.array_equal(np.sort(slots[slots >= 0]), np.arange(len(labels)))
        or not np.array_equal(slots[..., 0] < 0, slots[..., 1] < 0)
    ):
        raise ValueError("Expected a complete paired development join")
    valid = slots[..., 0] >= 0
    left, right = slots[valid].T
    ids = text[left]
    counts = np.bincount(ids, minlength=size)
    if (counts == 0).any() or not np.array_equal(ids, text[right]) or (audio[left] == audio[right]).any():
        raise ValueError("Each prompt needs both distinct recordings")
    cells = 2 * np.arange(slots.shape[1])[:, None, None] + np.arange(2)
    group = np.broadcast_to(cells, valid.shape)[valid]
    pairs = labels[slots[valid]]
    y = np.empty((size, 2), bool)
    groups = np.empty(size, np.int64)
    y[ids] = pairs
    groups[ids] = group
    if not np.array_equal(y[ids], pairs) or not np.array_equal(groups[ids], group):
        raise ValueError("The same hidden state acquired different labels or training cells")
    return y, counts, groups


def _rms(hidden):
    if (
        type(hidden) is not np.ndarray or hidden.ndim != 2 or hidden.dtype != np.float16
        or not hidden.size or not np.isfinite(hidden).all()
    ):
        raise ValueError("Expected finite pre-norm half states")
    x = hidden.astype(np.float64)
    return x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6)


def _project(x, basis):
    coefficients = np.einsum("ij,kj->ik", x, basis)
    projected = x - np.einsum("ik,kj->ij", coefficients, basis)
    lengths = np.linalg.norm(projected, axis=1, keepdims=True)
    return np.divide(projected, lengths, out=np.zeros_like(projected), where=lengths > 0)


def _kernel(x, anchors):
    dot = np.einsum("ij,kj->ik", x, anchors)
    return dot * (0.75 + 0.25 * dot)


def _ridge(gram, counts, target):
    weights = counts / counts.mean()
    return np.linalg.solve(gram + np.diag(0.03125 / weights), target)


def _routed(gram, counts, y):
    varies = y[:, 0] != y[:, 1]
    out = np.zeros((len(y), 3), np.float64)
    balance = np.empty(len(y), np.float64)
    for column, mask in enumerate((~varies, varies), start=1):
        if not mask.any():
            raise ValueError("Both invariant and changing actions are required")
        balance[mask] = counts[mask] / counts[mask].sum()
        out[mask, column] = _ridge(gram[np.ix_(mask, mask)], counts[mask], y[mask, 1])
    out[:, 0] = _ridge(gram, balance, 2.0 * varies - 1.0)
    return out


def fit(hidden, y, counts, groups):
    x = _rms(hidden)
    n, d = x.shape
    if (
        y.shape != (n, 2) or y.dtype != np.bool_ or counts.shape != (n,) or counts.dtype.kind != "i"
        or (counts <= 0).any() or groups.shape != (n,) or groups.dtype.kind != "i"
    ):
        raise ValueError("Expected paired action labels and positive multiplicities")
    center = x.mean(axis=0)
    variance = x.var(axis=0)
    if not (variance > 0).any():
        raise ValueError("Constant hidden states")
    scale = np.sqrt(np.maximum(variance, 0.05 * np.median(variance[variance > 0])))
    z = (x - center) / scale
    means = []
    rng = np.random.Generator(np.random.PCG64(57062))
    target = 2.0 * y - 1.0
    permuted = np.empty_like(target)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if target[rows].sum(axis=0).any() or np.ptp(counts[rows]):
            raise ValueError("Unbalanced development cell")
        means.append(z[rows].mean(axis=0))
        permuted[rows] = target[rng.permutation(rows)]
    means = np.stack(means)
    _, singular, vectors = np.linalg.svd(means - means.mean(axis=0), full_matrices=False)
    basis = vectors[singular > singular[0] * 1e-10]
    anchors = _project(z, basis)
    gram = _kernel(anchors, anchors)
    weights = np.column_stack((
        _routed(gram, counts, target),
        _ridge(gram, counts, target),
        _routed(gram, counts, permuted),
    ))
    state = dict(zip(FIELDS, (center, scale, basis, anchors, weights), strict=True))
    validate(state, n, d, len(means) - 1)
    return state


def validate(state, n=320, d=1024, max_rank=15):
    if set(state) != set(FIELDS) or any(
        type(a) is not np.ndarray or a.dtype != np.float64 or not np.isfinite(a).all()
        for a in state.values()
    ):
        raise ValueError("Malformed text state")
    basis = state["basis"]
    if (
        state["center"].shape != (d,) or state["scale"].shape != (d,) or (state["scale"] <= 0).any()
        or basis.ndim != 2 or basis.shape[1] != d or len(basis) > max_rank
        or not np.allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-10, rtol=0)
        or state["anchors"].shape != (n, d) or state["weights"].shape != (n, 8)
    ):
        raise ValueError("Misaligned text model")


def _endpoints(scores):
    route, fixed, sad = scores.T
    active = route > 0
    shared = np.where(route < 0, fixed, 0.0)
    return np.column_stack((np.where(active, -sad, shared), np.where(active, sad, shared)))


def predict(state, hidden):
    x = _rms(hidden)
    validate(state, len(state["anchors"]), x.shape[1], x.shape[1])
    z = _project((x - state["center"]) / state["scale"], state["basis"])
    scores = np.einsum("ij,jk->ik", _kernel(z, state["anchors"]), state["weights"])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite policy margin")
    return {
        "matched": _endpoints(scores[:, :3]),
        "direct": scores[:, 3:5],
        "permuted_text": _endpoints(scores[:, 5:]),
    }


def mix(endpoints, probability):
    if (
        endpoints.shape != (*probability.shape, 2) or endpoints.dtype != np.float64
        or probability.dtype.kind != "f" or not np.isfinite(endpoints).all()
        or not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any()
    ):
        raise ValueError("Invalid action endpoints or SAD probability")
    p = probability.astype(np.float64)
    with np.errstate(over="raise", invalid="raise"):
        return ((1 - p) * endpoints[..., 0] + p * endpoints[..., 1]).astype(np.float32)
