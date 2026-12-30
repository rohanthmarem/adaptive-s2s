from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from scripts import v6_copy_reply as model


PANELS = {"p46": 512, "p45": 42, "novel": 168}
TRAINED = ("ce", "contrast")
BASE = ("contrast", "ce", "no_copy")
WIDTH = 192
IDENTIFIER = re.compile(r"\b\d+\b")


def prior_turns(ids, mask, count, codec):
    if (
        ids.shape != (count, WIDTH) or ids.dtype != np.int64
        or mask.shape != ids.shape or mask.dtype != np.bool_
    ):
        raise ValueError("Invalid visible prior layout")
    turns = []
    for row, active in zip(ids, mask, strict=True):
        positions = np.flatnonzero(active)
        if not len(positions) or np.any(np.diff(positions) != 1):
            raise ValueError("Noncontiguous user history")
        raw = row[positions].tolist()
        if min(raw) < 0 or max(raw) >= 248044:
            raise ValueError("Padding or special inside prior")
        prior = codec.decode(raw, skip_special_tokens=False)
        if (
            not prior or prior.strip() != prior or "<|" in prior or "[Private" in prior
            or codec.encode(prior, add_special_tokens=False).ids != raw
        ):
            raise ValueError("Lossy or invalid user history")
        turns.append(prior)
    return tuple(turns)


def swap(prior):
    pair = list(IDENTIFIER.finditer(prior))
    if len(pair) != 2 or pair[0].group() == pair[1].group():
        raise ValueError("Expected exactly two distinct visible identifiers")
    a, b = pair
    return prior[:a.start()] + b.group() + prior[a.end():b.start()] + a.group() + prior[b.end():]


def identity(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def views(name):
    arms = (*BASE, "swap") if name == "p46" else BASE
    return tuple((arm, sign) for arm in arms for sign in (-1, 1)) + (("no_action", 0),)


def layout(name, n):
    shape = (n, len(views(name)))
    return {
        "selected": (bool, (*shape, WIDTH)),
        "operations": (np.int16, (*shape, model.CAP)),
        "sources": (np.int16, (*shape, model.CAP)),
        "text_sha256": (np.uint8, (*shape, 32)),
        "timing_ns": (np.int64, (*shape, 3)),
    }


def _forecast(states, arm, prior, sign):
    return model.realize(
        states["ce" if arm == "ce" else "contrast"], (prior,), sign,
        continuous=arm == "no_action", copy=arm != "no_copy",
    )


def _hash(text):
    return np.frombuffer(hashlib.sha256(text.encode()).digest(), np.uint8)


def _write(table, k, reply):
    if reply.selected and max(reply.selected) >= WIDTH:
        raise ValueError("Evidence beyond storage width")
    table["selected"][k][list(reply.selected)] = True
    end = len(reply.operations)
    table["operations"][k][:end] = reply.operations
    table["sources"][k][:end] = reply.sources
    table["text_sha256"][k] = _hash(reply.text)
    table["timing_ns"][k] = reply.timings_ns


def predict_panel(states, name, rows):
    table = {
        key: np.full(shape, -1 if key in ("operations", "sources") else 0, dtype)
        for key, (dtype, shape) in layout(name, len(rows)).items()
    }
    orders = tuple(enumerate(views(name)))
    for i, prior in enumerate(rows):
        for j, (arm, sign) in (reversed(orders) if i % 2 else orders):
            source = swap(prior) if arm == "swap" else prior
            reply = _forecast(states, arm, source, sign)
            _write(table, (i, j), reply)
    return table


def decode(state, source, table, k):
    packed = table["operations"][k]
    end = int((packed >= 0).sum())
    if not end or (packed[:end] < 0).any() or (packed[end:] != -1).any() or (table["sources"][k][end:] != -1).any():
        raise ValueError("Noncanonical operation padding")
    ops = tuple(packed[:end].tolist())
    origins = tuple(table["sources"][k][:end].tolist())
    selected = tuple(np.flatnonzero(table["selected"][k]).tolist())
    words, pieces = model.tokens((source,)), []
    for op, origin in zip(ops, origins, strict=True):
        if not 0 <= op < len(state.vocabulary):
            raise ValueError("Unknown operation")
        if 0 < op < len(model.SPECIAL):
            if origin not in range(len(words)):
                raise ValueError("Copy outside user message")
            token = words[origin]
            if "initial" in state.vocabulary[op]:
                token = token[0].upper() + token[1:]
            if state.vocabulary[op].startswith("space"):
                token = " " + token
            pieces.append(token)
        elif op:
            pieces.append(state.vocabulary[op].removeprefix("="))
    text = "".join(pieces)
    if not np.array_equal(table["text_sha256"][k], _hash(text)):
        raise ValueError("Forecast text digest mismatch")
    timing = tuple(table["timing_ns"][k].tolist())
    if not 0 < timing[0] <= timing[1] <= timing[2]:
        raise ValueError("Invalid prior-to-piece clock")
    reply = model.Reply(text, ops[-1] == model.EOS, selected, ops, origins, timing)
    model.audit(state, (source,), reply)
    return reply


def _times(times):
    med, p95 = np.quantile(times, (0.5, 0.95), axis=0)
    return {
        kind: {"p50": float(med[i]), "p95": float(p95[i])}
        for i, kind in enumerate(("tagged", "first_piece_or_eos", "complete"))
    }


def summary(name, table, priors):
    slots = {}
    for j, (arm, _) in enumerate(views(name)):
        slots.setdefault(arm, []).append(j)
    return {
        "prior_order": identity(priors),
        "rows": len(priors),
        "forecasts": int(table["operations"].shape[1] * len(priors)),
        "views": [[a, s] for a, s in views(name)],
        "ns": {arm: _times(table["timing_ns"][:, ix].reshape(-1, 3)) for arm, ix in slots.items()},
    }


def read_panel(states, name, table, rows, *, replay=False):
    fields = layout(name, len(rows))
    if not rows or set(table) != set(fields) or any(
        table[k].dtype != dtype or table[k].shape != shape for k, (dtype, shape) in fields.items()
    ):
        raise ValueError("Malformed forecast panel")
    outputs = {v: [] for v in views(name)}
    for i, prior in enumerate(rows):
        for j, (arm, sign) in enumerate(views(name)):
            source = swap(prior) if arm == "swap" else prior
            state = states["ce" if arm == "ce" else "contrast"]
            reply = decode(state, source, table, (i, j))
            if arm == "no_copy" and any(s >= 0 for s in reply.sources):
                raise ValueError("Pointer active in no-copy control")
            if replay:
                fresh = _forecast(states, arm, source, sign)
                if (reply.operations, reply.sources, reply.selected, reply.text) != (
                    fresh.operations, fresh.sources, fresh.selected, fresh.text,
                ):
                    raise ValueError("Forecast failed deterministic replay")
            outputs[arm, sign].append(reply)
    return {k: tuple(v) for k, v in outputs.items()}
