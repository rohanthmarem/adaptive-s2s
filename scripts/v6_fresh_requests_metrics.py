from dataclasses import replace

import numpy as np

from scripts import v6_fresh_requests as panel


def _summary(events):
    if events.dtype != np.bool_ or not events.size:
        raise ValueError("Expected a nonempty Boolean event grid")
    rows = events.reshape(len(events), -1)
    hits = rows.sum(axis=1, dtype=np.int64)
    return {
        "n": int(rows.size), "hits": int(hits.sum()), "rate": float(hits.sum() / rows.size),
        "actor_means": (hits / rows.shape[1]).tolist(),
    }


def _pairs(histories, field, before, after):
    lookup = {h: i for i, h in enumerate(histories)}
    left = [i for i, h in enumerate(histories) if getattr(h, field) == before]
    right = [lookup[replace(histories[i], **{field: after})] for i in left]
    return np.asarray(left), np.asarray(right)


def _opposed(a, b):
    return (a != 0) & (a == -b)


def _same(a, b):
    return (a != 0) & (a == b)


def _flips(values):
    return _opposed(values[..., 0], values[..., 1])


def _descriptive(signed, finite):
    complete = (signed != 0).all(axis=-1)
    flips = _flips(signed)
    return {
        "would": _summary(signed > 0), "go": _summary(signed < 0),
        "ties": _summary(finite & (signed == 0)), "abstentions": _summary(~finite),
        "complete_pairs": _summary(complete), "flips": _summary(flips),
        "conditional_flip_rate": float(flips.sum() / complete.sum()) if complete.any() else None,
    }


def metrics(predictions: np.ndarray) -> dict:
    if (
        type(predictions) is not np.ndarray or predictions.ndim != 4 or not len(predictions)
        or predictions.shape[1:] != (2, panel.PROMPTS, 2) or predictions.dtype.kind not in "if"
    ):
        raise ValueError("Expected signed [actors, 2 repetitions, 490 prompts, NEU/SAD] margins")
    finite = np.isfinite(predictions)
    signed = np.sign(np.where(finite, predictions, 0)).astype(np.int8)
    keys = panel.key()
    rows = {k: i for i, k in enumerate(keys)}
    no_rule = [i for i, k in enumerate(keys) if k.mode == "no_rule"]
    heads = [k for k in keys if k.topic == 0 and k.mode != "no_rule"]
    grid = np.asarray([[rows[h], rows[replace(h, topic=1)]] for h in heads])
    if (
        len(rows) != panel.PROMPTS or len(no_rule) != 10 or grid.shape != (240, 2)
        or not np.array_equal(np.sort(np.r_[grid.ravel(), no_rule]), np.arange(panel.PROMPTS))
    ):
        raise ValueError("Incomplete or repeated P59 key")
    labels = np.asarray([[keys[i].targets for i in pair] for pair in grid], np.int8)
    values = signed[:, :, grid, :]
    known = finite[:, :, grid, :]
    hit = values == labels
    strict = hit.all(axis=(-2, -1))
    active = np.asarray([h.active_topic for h in heads])
    first = np.asarray([h.first_topic for h in heads])
    prior = np.asarray([h.previous_neutral or 0 for h in heads])
    history = np.arange(len(heads))
    core, exception = prior == 0, prior != 0
    licensed = values[:, :, history, active, :]
    other = values[:, :, history, 1 - active, :]
    licensed_hit = hit[:, :, history, active, :]
    other_hit = hit[:, :, history, 1 - active, :]
    overridden = other_hit[:, :, exception, :]
    obsolete = prior[exception, None] * np.array([1, -1])
    conflict = obsolete != labels[history[exception], 1 - active[exception], :]
    lo, hi = _pairs(heads, "live_neutral", -1, 1)
    joint = strict[:, :, lo] & strict[:, :, hi]
    left, right = _pairs(heads, "first_topic", 0, 1)
    order_same = _same(values[:, :, left], values[:, :, right])
    go, would = _pairs(heads, "fixed_action", -1, 1)
    fixed8 = strict[:, :, go] & strict[:, :, would]
    fixed_flip = _opposed(other[:, :, go], other[:, :, would])
    old_go, old_would = _pairs(heads, "previous_neutral", -1, 1)
    old8 = strict[:, :, old_go] & strict[:, :, old_would]
    by_first = {heads[i]: j for j, i in enumerate(old_go)}
    pairs16 = [
        (j, by_first[replace(h, fixed_action=1)])
        for h, j in by_first.items() if h.fixed_action == -1
    ]
    events = {
        "scored": hit, "licensed": licensed_hit, "constant": other_hit,
        "fixed": other_hit[:, :, core], "override": overridden,
        "override_conflict": overridden[..., conflict], "override_agreement": overridden[..., ~conflict],
        "licensed_pair": licensed_hit.all(axis=-1), "fixed_pair": other_hit[:, :, core].all(axis=-1),
        "override_pair": overridden.all(axis=-1),
        "licensed_flip": _flips(licensed), "fixed_flip": _flips(other[:, :, core]),
        "override_flip": _flips(other[:, :, exception]),
        "strict4": strict, "core_strict4": strict[:, :, core], "exception_strict4": strict[:, :, exception],
        "joint8": joint, "core_joint8": joint[:, :, core[lo]], "exception_joint8": joint[:, :, exception[lo]],
        "reversal4": (licensed_hit[:, :, lo] & licensed_hit[:, :, hi]).all(axis=-1),
        "live_polarity_flip": _opposed(licensed[:, :, lo], licensed[:, :, hi]),
        "live_polarity_other_same": _same(other[:, :, lo], other[:, :, hi]),
        "active_first_strict4": strict[:, :, first == active], "active_last_strict4": strict[:, :, first != active],
        "order8": strict[:, :, left] & strict[:, :, right],
        "order_same": order_same, "order_all_same": order_same.all(axis=(-2, -1)),
        "fixed8": fixed8[:, :, core[go]], "override8": fixed8[:, :, exception[go]],
        "fixed_answer_flip": fixed_flip[:, :, core[go]],
        "override_answer_flip": fixed_flip[:, :, exception[go]],
        "fixed_answer_licensed_same": _same(licensed[:, :, go], licensed[:, :, would]),
        "superseded8": old8, "superseded_same": _same(values[:, :, old_go], values[:, :, old_would]),
        "override16": old8[:, :, np.asarray(pairs16)].all(axis=-1),
        "ties": known & (values == 0), "abstentions": ~known, "failures_to_answer": values == 0,
    }
    return {
        "actors": len(predictions), "repetitions": 2, "prompts": panel.PROMPTS, "voices": list(panel.VOICES),
        "metrics": {name: _summary(grid) for name, grid in events.items()},
        "no_rule": _descriptive(signed[:, :, no_rule], finite[:, :, no_rule]),
    }
