from __future__ import annotations

import numpy as np

from scripts import v6_copy_reply_capture as legacy
from scripts import v6_span_reply as model
from scripts.v6_span_reply_lattice import segments


ARMS = ("span", "no_gap", "no_lexical", "no_copy")
PANELS = legacy.PANELS


def views(name):
    if name not in PANELS:
        raise ValueError("Unknown forecast panel")
    arms = (*ARMS, "swap") if name == "p46" else ARMS
    return tuple((arm, sign) for arm in arms for sign in (-1, 1)) + (("no_action", 0),)


def layout(name, count):
    return {
        field: (dtype, (count, len(views(name)), *shape[2:]))
        for field, (dtype, shape) in legacy.layout(name, count).items()
    }


def forecast(state, prior, arm, sign):
    return model.realize(
        state, (prior,), sign, allow_gap=arm != "no_gap", lexical=arm != "no_lexical",
        continuous=arm == "no_action", copy=arm != "no_copy",
    )


def predict_panel(state, name, priors):
    table = {
        key: np.full(dims, -1 if key in ("operations", "sources") else 0, dtype=dtype)
        for key, (dtype, dims) in layout(name, len(priors)).items()
    }
    order = tuple(enumerate(views(name)))
    for i, prior in enumerate(priors):
        for j, (arm, sign) in (reversed(order) if i % 2 else order):
            source = legacy.swap(prior) if arm == "swap" else prior
            legacy._write(table, (i, j), forecast(state, source, arm, sign))
    return table


def summary(name, table, priors):
    slots = {}
    for j, (arm, _) in enumerate(views(name)):
        slots.setdefault(arm, []).append(j)
    return {
        "rows": len(priors), "prior_order": legacy.identity(priors),
        "forecasts": len(views(name)) * len(priors), "views": [[a, s] for a, s in views(name)],
        "ns": {arm: legacy._times(table["timing_ns"][:, ix].reshape(-1, 3)) for arm, ix in slots.items()},
    }


def _trace(reply):
    return reply.selected, reply.operations, reply.sources, reply.text


def read_panel(state, name, table, priors, *, replay):
    spec = layout(name, len(priors))
    if not priors or set(table) != set(spec) or any(
        table[k].dtype != dtype or table[k].shape != dims for k, (dtype, dims) in spec.items()
    ):
        raise ValueError("Malformed span forecasts")
    outputs = {slot: [] for slot in views(name)}
    for i, prior in enumerate(priors):
        for j, (arm, sign) in enumerate(views(name)):
            source = legacy.swap(prior) if arm == "swap" else prior
            reply = legacy.decode(state.decoder, source, table, (i, j))
            pieces = segments(reply.selected, len(model.surface.tokens((source,))))
            if arm == "no_gap" and len(pieces) > 1:
                raise ValueError("Gap present in contiguous control")
            if arm == "no_copy" and any(k >= 0 for k in reply.sources):
                raise ValueError("Pointer active in no-copy control")
            if replay and _trace(forecast(state, source, arm, sign)) != _trace(reply):
                raise ValueError("Span replay mismatch")
            outputs[arm, sign].append(reply)
        for arm in ARMS:
            if outputs[arm, -1][i].selected != outputs[arm, 1][i].selected:
                raise ValueError("Action leaked into evidence selection")
        base = outputs["span", -1][i].selected
        if any(outputs[slot][i].selected != base for slot in (("no_copy", -1), ("no_action", 0))):
            raise ValueError("Decoder control changed evidence selection")
        if name == "p46":
            for sign in (-1, 1):
                if _trace(outputs["span", sign][i])[:3] != _trace(outputs["swap", sign][i])[:3]:
                    raise ValueError("Identity swap changed operations or evidence positions")
    return {key: tuple(rows) for key, rows in outputs.items()}
