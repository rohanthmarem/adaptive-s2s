from __future__ import annotations

import hashlib
import json

import numpy as np

from scripts import v6_copy_reply as surface
from scripts import v6_copy_reply_capture as traces
from scripts import v6_evidence_gate as evidence
from scripts import v6_span_reply_capture as span
from scripts.v6_span_reply_lattice import segments


TOPICS = 24
STYLES = 12
ORDERS = 2
STATES = 8
SHAPE = (TOPICS, STYLES, ORDERS, STATES)
COUNT = TOPICS * STYLES * ORDERS * STATES
FROZEN = {"supported": "true", "placebo": "permuted"}
ARMS = ("plain", *FROZEN)
SIGNS = (-1, 1)
SLOTS = tuple((arm, sign) for sign in (*SIGNS, 0) for arm in ARMS)
FIELDS = (*traces.layout("p46", COUNT), "permitted")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode() + b"\n"


def identity(prior):
    return digest(prior.encode("utf-8"))


def visible(raw, *, size=COUNT):
    if not isinstance(raw, bytes) or not raw.endswith(b"\n") or len(raw) > 4096 * size:
        raise ValueError("Invalid P82 public packet")
    rows = []
    for line in raw.splitlines(keepends=True):
        item = json.loads(line)
        if type(item) is not dict or set(item) != {"prior"} or line != encoded(item):
            raise ValueError("Only canonical prior text can reach the generator")
        prior = item["prior"]
        if (
            type(prior) is not str or not prior.isascii() or not prior.isprintable()
            or prior != " ".join(prior.split()) or any(m in prior for m in ("[", "]", "<|", "{", "}"))
            or not 0 < len(surface.tokens((prior,))) <= traces.WIDTH
        ):
            raise ValueError("Invalid dialogue history")
        rows.append(prior)
    ids = list(map(identity, rows))
    if len(rows) != size or len(set(ids)) != size or ids != sorted(ids):
        raise ValueError("Incomplete, repeated or reordered P82 histories")
    return tuple(rows)


def reply(state, gates, prior, system, sign):
    if system not in ARMS or type(sign) is not int or sign not in (-1, 1, 0):
        raise ValueError("Unknown P82 reader or sign")
    arm = "span" if sign else "no_action"
    if system == "plain":
        return span.forecast(state, prior, arm, sign)
    return evidence.generate(state, gates[FROZEN[system]], prior, arm, sign)


def layout(size):
    basis = traces.layout("p46", size)
    result = {
        key: (dtype, (size, len(SLOTS), *shape[2:])) for key, (dtype, shape) in basis.items()
    }
    return result | {"permitted": (bool, (size, len(FROZEN)))}


def validate(arrays, size):
    shape = layout(size)
    if (
        size <= 0 or set(arrays) != set(shape)
        or any(type(x) is not np.ndarray or (x.dtype, x.shape) != shape[name] for name, x in arrays.items())
    ):
        raise ValueError("Misaligned P82 numeric capture")


def permitted(gates, prior):
    if set(gates) != set(FROZEN.values()):
        raise ValueError("Expected both frozen P77 gates")
    result = tuple(gates[name].permits(prior) for name in FROZEN.values())
    if any(type(bit) is not bool for bit in result):
        raise ValueError("Evidence decision must be boolean")
    return result


def order(index):
    shift = index % len(SLOTS)
    sequence = tuple(range(shift, len(SLOTS))) + tuple(range(shift))
    return sequence[::-1] if (index // len(SLOTS)) % 2 else sequence


def predict(state, gates, priors):
    if not priors:
        raise ValueError("Missing P82 visible requests")
    table = {
        key: np.full(shape, -1 if key in ("operations", "sources") else 0, dtype)
        for key, (dtype, shape) in layout(len(priors)).items()
    }
    for i, prior in enumerate(priors):
        table["permitted"][i] = permitted(gates, prior)
        for j in order(i):
            output = reply(state, gates, prior, *SLOTS[j])
            surface.audit(state.decoder, (prior,), output)
            traces._write(table, (i, j), output)
    validate(table, len(priors))
    return table


def _check(outputs, allowed):
    for system in ARMS:
        if len({outputs[system, s].selected for s in (*SIGNS, 0)}) != 1:
            raise ValueError("Evidence changed with the action")
    for name, bit in zip(FROZEN, allowed, strict=True):
        for sign in (*SIGNS, 0):
            item = outputs[name, sign]
            if bit:
                if span._trace(item) != span._trace(outputs["plain", sign]):
                    raise ValueError("Permitted output changed the original generator")
            elif item.selected or any(position >= 0 for position in item.sources):
                raise ValueError("Vetoed output used a source")


def decoded(state, gates, priors, arrays, *, replay=False):
    validate(arrays, len(priors))
    for i, prior in enumerate(priors):
        bits = permitted(gates, prior)
        if not np.array_equal(arrays["permitted"][i], bits):
            raise ValueError("Gate decision changed")
        outputs = {}
        width = len(surface.tokens((prior,)))
        for j, slot in enumerate(SLOTS):
            output = traces.decode(state.decoder, prior, arrays, (i, j))
            segments(output.selected, width)
            if replay:
                fresh = reply(state, gates, prior, *slot)
                if fresh.stopped is not output.stopped or span._trace(fresh) != span._trace(output):
                    raise ValueError("P82 operations, stop, selected evidence or output did not replay")
            outputs[slot] = output
        _check(outputs, bits)
        yield outputs


def clocks(arrays):
    return {
        f"{arm}_{sign}": traces._times(arrays["timing_ns"][:, j]) for j, (arm, sign) in enumerate(SLOTS)
    }
