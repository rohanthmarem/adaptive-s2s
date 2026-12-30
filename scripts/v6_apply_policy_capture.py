from __future__ import annotations

from time import perf_counter_ns

import numpy as np

from scripts import v6_apply_policy as model
from scripts import v6_scope_choice_capture as frozen


SCHEMA = ("offsets", "indices", "scores", "presence", "roles", "candidates", "actions", "digests")
BASELINES = {"P76": "matched", "P68": "P68", "P61": "P61", "P58": "P58"}
SELECTORS = (*model.HEADS, "forced_choice", "last_only", *BASELINES)
READERS = (*SELECTORS, "learned_mode", "no_binding")


def _check_decision(left, right):
    if (
        left.index != right.index or left.presence != right.presence
        or not np.array_equal(left.logits, right.logits)
        or not np.array_equal(left.scores, right.scores)
        or not np.array_equal(left.roles, right.roles)
    ):
        raise ValueError("P79 single-request parity changed")


def profile(state, prompt, *, rows, encoder):
    encoder.clear()
    calls = encoder.stats()["batches"]
    before = perf_counter_ns()
    cold = model.resolve(state, prompt, rows=rows, encoder=encoder)
    elapsed = perf_counter_ns() - before
    count = encoder.stats()["batches"] - calls
    start = perf_counter_ns()
    cached = model.resolve(state, prompt, rows=rows, encoder=encoder)
    warm = perf_counter_ns() - start
    _check_decision(cold, cached)
    if count <= 0 or encoder.stats()["batches"] - calls != count:
        raise ValueError("P79 cached request missed the frozen encoder cache")
    return {"cold_ns": elapsed, "cached_ns": warm, "batches": count}


def _one(state, messages, rows, encoder):
    sentences, request = model.local.parse(messages)
    args = state.p68, state.old_rank, sentences, request
    main = model.evidence(*args, rows=rows, encoder=encoder)
    words = model.evidence(*args, rows=None, encoder=None, lexical=state.lexical)
    decisions = [model.decide(state, words if arm == "lexical" else main, arm) for arm in model.HEADS]
    _check_decision(decisions[0], model.resolve(state, messages, rows=rows, encoder=encoder))
    return (
        [-1 if result.index is None else result.index for result in decisions],
        np.column_stack([result.scores for result in decisions]),
        [result.presence for result in decisions],
        decisions[0].roles, main.candidates, main.actions,
    )


def forecast(state, messages, *, rows, encoder):
    model.validate(state)
    if not messages or encoder is None:
        raise ValueError("P79 needs requests and the frozen encoder")
    indices, scores, presence, roles, candidates, actions = zip(*(
        _one(state, message, rows, encoder) for message in messages
    ), strict=True)
    audit = {
        "offsets": np.cumsum([0, *map(len, scores)], dtype=np.int64),
        "indices": np.asarray(indices, np.int64), "scores": np.vstack(scores),
        "presence": np.asarray(presence, np.float64), "roles": np.vstack(roles),
        "candidates": np.vstack(candidates), "actions": np.vstack(actions), "digests": frozen.digests(messages),
    }
    validate(audit)
    return audit


def validate(audit):
    if set(audit) != set(SCHEMA) or any(type(x) is not np.ndarray for x in audit.values()):
        raise ValueError("Unexpected P79 capture schema")
    offsets = audit["offsets"]
    if offsets.ndim != 1 or offsets.dtype != np.int64 or len(offsets) < 2 or offsets[0] or (np.diff(offsets) <= 0).any():
        raise ValueError("Invalid P79 evidence offsets")
    q, c, h = len(offsets) - 1, offsets[-1], len(model.HEADS)
    shapes = {
        "indices": (np.int64, (q, h)), "scores": (np.float64, (c, h)), "presence": (np.float64, (q, h)),
        "roles": (np.float64, (c, model.ROLES)), "candidates": (np.float64, (c, 2)),
        "actions": (np.float64, (c, 2)), "digests": (np.int8, (q, 32)),
    }
    for key, (dtype, shape) in shapes.items():
        value = audit[key]
        if value.dtype != dtype or value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Invalid P79 audit array")
    shared, binding = audit["actions"].T
    literal = np.column_stack([shared, shared])
    contingent = np.column_stack([-binding, binding])
    endpoints = audit["candidates"]
    valid = (endpoints == literal).all(axis=1) | (endpoints == contingent).all(axis=1) | (endpoints == 0).all(axis=1)
    if not valid.all():
        raise ValueError("Noncanonical P61 candidate endpoint")
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        computed = model.choices(audit["scores"][a:b].T, audit["presence"][i])
        if not np.array_equal(computed, audit["indices"][i]):
            raise ValueError("Support choice does not match P79 evidence")


def aligned(audit, legacy):
    validate(audit)
    frozen.validate(legacy)
    if any(not np.array_equal(audit[k], legacy[k]) for k in ("offsets", "digests", "candidates")):
        raise ValueError("P79 requests or P61 candidates differ from the frozen readers")


def selections(audit, legacy):
    offsets = audit["offsets"]
    forced = [
        model.choices(audit["scores"][a:b, 0][None], np.ones(1))[0]
        for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    return {
        **dict(zip(model.HEADS, audit["indices"].T, strict=True)),
        "forced_choice": np.asarray(forced, np.int64), "last_only": np.diff(offsets) - 1,
        **{key: legacy["indices"][:, frozen.model.SELECTORS.index(arm)] for key, arm in BASELINES.items()},
    }


def edges(audit, legacy):
    indices = selections(audit, legacy)
    result = {name: frozen.gather(audit, ids) for name, ids in indices.items()}
    shared, binding = audit["actions"].T
    role = audit["roles"][:, -1, None]
    flat = np.column_stack((shared, shared))
    conditioned = np.column_stack((-binding, binding))
    rerouted = np.where(role > 0, conditioned, np.where(role < 0, flat, 0.0))
    for name, values in (("learned_mode", rerouted), ("no_binding", flat)):
        result[name] = frozen.gather(audit | {"candidates": values}, indices["matched"])
    return result


def paired_table(audit, legacy, alignment):
    from scripts.v6_update_choice_capture import blend

    readers = edges(audit, legacy)
    mask, posterior = alignment["available"], alignment["posterior"]
    result = {name: blend(alignment, endpoints, mask) for name, endpoints in readers.items()}
    result["uniform"] = blend(alignment | {"posterior": np.full_like(posterior, 0.5)}, readers["matched"], mask)
    result["inverse"] = blend(alignment | {"posterior": 1.0 - posterior.astype(np.float64)}, readers["matched"], mask)
    baseline = frozen.paired_table(legacy, alignment)
    for key, arm in BASELINES.items():
        if any(not np.array_equal(result[key][k], baseline[arm][k]) for k in ("available", "margins")):
            raise ValueError("P79 changed a frozen paired forecast")
    return result


def transfer_table(audit, legacy, alignment):
    from scripts import v6_fresh_transfer as transfer

    readers = edges(audit, legacy)
    table = {
        name: {arm: transfer.decide(pair, alignment["topic"], p) for arm, p in alignment.items() if arm != "topic"}
        for name, pair in readers.items()
    }
    baseline = frozen.transfer_table(legacy, alignment)
    for key, arm in BASELINES.items():
        if any(not np.array_equal(table[key][k], v) for k, v in baseline[arm].items()):
            raise ValueError("P79 changed a frozen P59 forecast")
    return table
