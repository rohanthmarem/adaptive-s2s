import numpy as np

from adaptive_s2s import calm_specialist as fixed

ARMS = (
    "gated",
    "guided_medium232",
    "family",
    "balanced",
    "excess",
    "foreign",
    "unweighted",
    "symmetric",
    "large_only",
    "reverse",
    "constant",
)
KEEP = 8
C = fixed.CALM
N = fixed.NEUTRAL


def validate_rows(plan, actors, own):
    if plan.dtype.kind != "i" or np.any((plan < -1) | (plan >= len(actors))):
        raise ValueError("Invalid reference index")
    valid = plan >= 0
    if np.any(valid[..., 1:] & ~valid[..., :-1]):
        raise ValueError("Missing entries inside history")
    i, turn, slot = np.nonzero(valid)
    if np.any((actors[plan[i, turn, slot]] == actors[turn]) != own):
        raise ValueError("Wrong actor in logit reference")
    return valid.sum(-1)


def validate(large, small, actors, own, foreign):
    if (
        large.shape != small.shape
        or large.ndim != 4
        or large.shape[0] != 3
        or not large.size
        or large.shape[-1] != 8
        or any(z.dtype != np.float32 or not np.isfinite(z).all() for z in (large, small))
        or actors.shape != (large.shape[2],)
        or actors.dtype.kind not in "iuUS"
        or own.shape != (*large.shape[1:3], KEEP)
        or foreign.shape != own.shape
    ):
        raise ValueError("Expected matched scores with three starts and past-only reference chains")
    sizes = validate_rows(own, actors, True)
    if not np.array_equal(sizes, validate_rows(foreign, actors, False)):
        raise ValueError("Changed donor history length")
    for order, counts in zip(own, sizes, strict=True):
        check_chain(order, counts, actors)


def check_chain(order, counts, actors):
    starts = np.flatnonzero(counts == 0)
    if not np.array_equal(np.sort(actors[starts]), np.unique(actors)):
        raise ValueError("Expected one first turn per speaker")
    ids = np.flatnonzero(counts)
    previous = order[ids, counts[ids] - 1]
    if len(np.unique(previous)) != len(previous):
        raise ValueError("Forked history")
    next_turn = np.full(len(order), -1, int)
    next_turn[previous] = ids
    total = 0
    for i in starts:
        context = []
        while i >= 0:
            if context != order[i, : counts[i]].tolist() or total >= len(order):
                raise ValueError("Inconsistent rolling context")
            context = (context + [int(i)])[-KEEP:]
            total += 1
            i = next_turn[i]
    if total != len(order):
        raise ValueError("History contains an unreachable turn")


def past_average(odds, log_weights, indices):
    orders = np.arange(indices.shape[0])[:, None, None]
    prev = indices.clip(min=0)
    values = odds[:, orders, prev]
    scores = log_weights[:, orders, prev]
    valid = indices[None] >= 0
    supported = valid.any(-1)
    maximum = np.where(supported, np.where(valid, scores, -np.inf).max(-1), 0.0)
    weights = np.exp(np.where(valid, scores - maximum[..., None], -np.inf))
    means = np.zeros(odds.shape, np.float64)
    return np.divide((weights * values).sum(-1), weights.sum(-1), out=means, where=supported)


def split_scores(scores, odds):
    result = scores.copy()
    family = np.logaddexp(scores[..., C].astype(float), scores[..., N])
    result[..., C] = family - np.logaddexp(0, -odds)
    result[..., N] = family - np.logaddexp(0, odds)
    if not np.isfinite(result).all():
        raise ValueError("Invalid conditional scores")
    return result


def methods(large, small, actors, own, foreign):
    validate(large, small, actors, own, foreign)
    yield "gated", large
    yield "guided_medium232", small
    for name in ("family", "balanced"):
        yield name, fixed.combine(large, small, name)
    previous = large.astype(np.float64)
    log_weights = np.logaddexp(previous[..., N], previous[..., C]) - np.logaddexp.reduce(
        previous, axis=-1
    )
    a = small[..., C].astype(float) - small[..., N]
    raw = previous[..., C] - previous[..., N]
    average = past_average(a, log_weights, own)
    correction = average.clip(min=0)
    yield "excess", split_scores(large, a - correction)
    yield "foreign", split_scores(large, a - past_average(a, log_weights, foreign).clip(min=0))
    yield "unweighted", split_scores(large, a - past_average(a, np.zeros_like(a), own).clip(min=0))
    yield "symmetric", split_scores(large, a - average)
    yield "large_only", split_scores(large, raw - past_average(raw, log_weights, own).clip(min=0))
    yield "reverse", split_scores(large, -a - correction)
    yield "constant", split_scores(large, np.zeros_like(a))
