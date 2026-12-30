from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from scripts import v6_copy_reply_capture as old
from scripts import v6_grounded_step as step


COUNTS = {"held": step.COUNT, "p82": 4608, "p46": 512, "P59": 490, "p45": 42, "novel": 168}
FACT = ("held", "p82", "p46")
RULE = ("held", "P59", "p45", "novel")
BASE_FACT = ("P73", "P77", "permuted")
BASE_RULE = ("P79", "P58", "P68", "P61", "shuffled_support", "no_nli")
SWAP = "swapped_identifiers"


@dataclass(frozen=True, slots=True)
class Packet:
    items: tuple[step.Input, ...]
    original: tuple = ()

    def __post_init__(self):
        if not self.items or (self.original and (
            len(self.items) != len(self.original) or any(
                step.Input.from_messages(prompt) != item
                for item, prompt in zip(self.items, self.original, strict=True)
            )
        )):
            raise ValueError("Missing inputs or changed canonical history")

    def refs(self):
        return np.stack([hashrow(item.encoded()) for item in self.items])


def hashrow(raw):
    return np.frombuffer(hashlib.sha256(raw).digest(), dtype=np.uint8)


def trace(reply):
    return hashrow(step.canonical((reply.text, reply.stopped, reply.selected, reply.operations, reply.sources)))


def arms(name, reference):
    return (BASE_FACT, BASE_RULE) if reference else (
        (*step.SYSTEMS, SWAP) if name == "held" else step.SYSTEMS, step.SYSTEMS,
    )


def blanks(name, packet, reference):
    if name not in COUNTS:
        raise ValueError("Unknown evaluation panel")
    n = len(packet.items)
    result = {"refs": packet.refs()}
    facts, policies = arms(name, reference)
    if name in FACT:
        result["path"] = np.full((n, len(facts), step.MAX_PATH), -1, np.int16)
        result["trace"] = np.zeros((n, len(facts), len(step.SIGNS), 32), np.uint8)
        if reference:
            result["permitted"] = np.zeros((n, 2), bool)
    if name in RULE:
        offsets = np.cumsum([0, *(step.view(row).size for row in packet.items)], dtype=np.int64)
        result.update({
            "offsets": offsets,
            "candidates": np.full((offsets[-1], 2), np.nan, np.float64),
            "index": np.full((n, len(policies)), -2, np.int16),
        })
    if not reference:
        result["margins"] = np.full((n, len(step.SYSTEMS), 4), np.nan, np.float64)
    return result


def path_at(row):
    length = int((row >= 0).sum())
    if (row[:length] < 0).any() or (row[length:] != -1).any():
        raise ValueError("Invalid path padding")
    return tuple(map(int, row[:length]))


def fact_record(table, i, j, replies):
    if len(replies) != len(step.SIGNS) or len({reply.selected for reply in replies}) != 1:
        raise ValueError("Evidence changed with the action setting")
    path = replies[0].selected
    table["path"][i, j, :len(path)] = path
    for k, reply in enumerate(replies):
        table["trace"][i, j, k] = trace(reply)


def validate(name, packet, table, reference):
    shape = blanks(name, packet, reference)
    if set(shape) != set(table) or any(
        type(x) is not np.ndarray or x.shape != shape[k].shape or x.dtype != shape[k].dtype
        or not np.isfinite(x).all() for k, x in table.items()
    ):
        raise ValueError("Invalid P84 capture fields")
    if any(k in shape and not np.array_equal(shape[k], table[k]) for k in ("offsets", "refs")):
        raise ValueError("Reordered or rebound public inputs")
    if not reference:
        forced = step.SYSTEMS.index("forced_choice")
        margins = table["margins"]
        if not np.array_equal(margins[:, 0, :2], margins[:, forced, :2]):
            raise ValueError("Forcing an answer changed a learned presence margin")
        blind = step.SYSTEMS.index("no_request")
        seen = {}
        for i, item in enumerate(packet.items):
            other = seen.setdefault(item.history, i)
            if any(
                not np.array_equal(table[k][i, blind], table[k][other, blind])
                for k in ("margins", "index", "path", "trace") if k in table
            ):
                raise ValueError("The request-blind reader depends on the current query")
    if name in FACT:
        if not table["trace"].any(axis=-1).all():
            raise ValueError("Missing signed reply hash")
        for item, all_paths in zip(packet.items, table["path"], strict=True):
            width = len(step.view(item).words)
            for row in all_paths:
                step.segments(path_at(row), width)
        if reference:
            expected = np.where(table["permitted"][..., None], table["path"][:, :1], -1)
            if not np.array_equal(table["path"][:, 1:], expected):
                raise ValueError("Frozen P77 gate changed the P73 evidence")
        else:
            paths = table["path"][:, :forced]
            chosen = paths[..., 0] >= 0
            if (
                (table["path"][:, forced, 0] < 0).any()
                or (np.where(chosen, 1, -1) * margins[:, :forced, 0] < -1e-8).any()
                or not np.array_equal(paths[chosen[:, 0], 0], table["path"][chosen[:, 0], forced])
            ):
                raise ValueError("Evidence does not match the learned path competition")
            if name == "held" and not np.array_equal(table["path"][:, -1], table["path"][:, 0]):
                raise ValueError("Changing numerical identity affected the chosen path")
    if name in RULE:
        indices = table["index"]
        edges = table["candidates"]
        if (
            (indices < -1).any() or (indices >= np.diff(table["offsets"])[:, None]).any()
            or not np.array_equal(np.abs(edges[:, 0]), np.abs(edges[:, 1]))
            or not reference and (indices[:, step.SYSTEMS.index("forced_choice")] < 0).any()
        ):
            raise ValueError("Invalid frozen policy binding")
        if not reference:
            chosen = indices[:, 0] >= 0
            if (
                (margins[:, :forced, 1][indices[:, :forced] >= 0] <= 0).any()
                or margins[..., 2:][indices < 0].any()
                or not np.array_equal(indices[chosen, 0], indices[chosen, forced])
            ):
                raise ValueError("Sentence choice disagrees with the presence or action logits")


def binding(table, indices):
    offsets, edges = table["offsets"], table["candidates"]
    if (
        indices.dtype.kind != "i" or indices.shape != (len(offsets) - 1,) or (indices < -1).any()
        or (indices >= np.diff(offsets)).any()
    ):
        raise ValueError("Bad rule choice")
    return np.where(indices[:, None] >= 0, edges[offsets[:-1] + np.maximum(0, indices)], 0.0)


def check_alignment(table, baseline):
    for key in ("refs", "offsets", "candidates"):
        if key in table or key in baseline:
            if key not in table or key not in baseline or not np.array_equal(table[key], baseline[key]):
                raise ValueError("Reference and P84 candidate tables differ")


def pack(tables):
    return {name + "__" + k: v for name, table in tables.items() for k, v in table.items()}


def unpack(values, panels, reference):
    if set(panels) != set(COUNTS):
        raise ValueError("Missing evaluation panel")
    tables = {}
    for name, n in COUNTS.items():
        group = {k.split("__", 1)[1]: x for k, x in values.items() if k.startswith(name + "__")}
        if len(panels[name].items) != n:
            raise ValueError("Incorrect panel count")
        validate(name, panels[name], group, reference)
        tables[name] = group
    if set(pack(tables)) != set(values):
        raise ValueError("Unregistered panel fields")
    return tables


def summarize(samples):
    result = {}
    for key, data in sorted(samples.items()):
        if not data or min(data) < 0:
            raise ValueError("Invalid timing sample")
        a, b = np.percentile(data, (50, 95), method="linear")
        result[key] = {"n": len(data), "median_ms": float(a) / 1e6, "p95_ms": float(b) / 1e6}
    return result


def swaps(item):
    altered = step.Input(old.swap(item.history), item.request)
    if (
        step.view(item) != step.view(altered) or step.local.parse(item.messages()) != step.local.parse(altered.messages())
        or item.history == altered.history or old.swap(altered.history) != item.history
    ):
        raise ValueError("Identifier manipulation changed encoder inputs")
    return altered


def predictions(item, states, encode, infer, clocks, *, swap):
    layout = step.view(item)
    begin = perf_counter_ns()
    x = encode(layout)
    encoded = perf_counter_ns()
    main, forced = infer(states["shared"], layout, x)
    elapsed = perf_counter_ns() - begin
    clocks["encode"].append(encoded - begin)
    clocks["shared_read"].append(elapsed)
    choices = {"shared": main, "forced_choice": forced}
    for name in ("no_added", "shuffled_labels"):
        choices[name] = infer(states[name], layout, x)[0]
    if item.request:
        unbound = step.view(step.Input(item.history))
        choices["no_request"] = infer(states["shared"], unbound, encode(unbound))[0]
    else:
        choices["no_request"] = main
    if swap:
        test = step.view(swaps(item))
        choices[SWAP] = infer(states["shared"], test, encode(test))[0]
        if choices[SWAP] != main:
            raise ValueError("Swapping identifiers changed the prediction")
    return choices, elapsed


def learned(name, packet, states, encoder, infer, base, rows, decoder, guard):
    table = blanks(name, packet, False)
    clocks = defaultdict(list)
    for i, item in enumerate(packet.items):
        if i % 8 == 0:
            guard()
        decisions, cost = predictions(item, states, encoder, infer, clocks, swap=name == "held")
        for k, arm in enumerate(step.SYSTEMS):
            y = decisions[arm].check(step.view(item))
            table["margins"][i, k] = (y.fact_margin, y.rule_margin, *y.auxiliary)
        if name in RULE:
            start = perf_counter_ns()
            options = step.candidates(base, item, rows)
            elapsed = perf_counter_ns() - start
            clocks["p61_bind"].append(elapsed)
            cost += elapsed
            a, b = table["offsets"][i:i + 2]
            if options.shape != (b - a, 2):
                raise ValueError("Incomplete P61 candidate matrix")
            table["candidates"][a:b] = options
            table["index"][i] = [decisions[arm].index for arm in step.SYSTEMS]
        if name in FACT:
            for j, arm in enumerate(arms(name, False)[0]):
                text = item.history if arm != SWAP else old.swap(item.history)
                path = decisions[arm].path
                replies = tuple(step.render(decoder, text, path, sign) for sign in step.SIGNS)
                fact_record(table, i, j, replies)
                if arm == "shared":
                    original = replies
                    for reply in replies[:2]:
                        _, first, entire = reply.timings_ns
                        clocks["render"].append(entire)
                        clocks["sum_to_first"].append(cost + first)
                        clocks["sum_to_end"].append(cost + entire)
                if arm == SWAP and any(
                    (a.sources, a.operations) != (b.sources, b.operations)
                    for a, b in zip(original, replies, strict=True)
                ):
                    raise ValueError("Changing identifiers altered the decoder operations or pointer trace")
    guard()
    validate(name, packet, table, False)
    return table, summarize(clocks)


def replay_row(decoder, item, i, name, table, reference):
    cache, result = {}, {}
    for k, arm in enumerate(arms(name, reference)[0]):
        path = path_at(table["path"][i, k])
        text = old.swap(item.history) if arm == SWAP else item.history
        key = (text, path)
        if key not in cache:
            cache[key] = {sign: step.render(decoder, text, path, sign) for sign in step.SIGNS}
        replies = cache[key]
        if any(
            not np.array_equal(trace(replies[sign]), table["trace"][i, k, j])
            for j, sign in enumerate(step.SIGNS)
        ):
            raise ValueError("Decoder replay failed")
        result[arm] = replies
    return result
