from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from scripts import v6_scope_choice as model


SCHEMA = ("offsets", "indices", "candidates", "scores", "digests")
ORIGINAL = {"P68": "matched", "P61": "p61_matched", "P58": "p58_matched"}


def digests(messages):
    def digest(m):
        raw = json.dumps(m, ensure_ascii=False, separators=(",", ":")).encode()
        return np.frombuffer(hashlib.sha256(raw).digest(), np.int8)

    return np.stack([digest(m) for m in messages])


def _choices(scores):
    columns = dict(zip(model.SELECTORS, scores.T, strict=True))
    old = model.base.select(columns["P61"])
    correction = model.update.winner(columns["P68"])
    selected = [model.update.winner(columns[k]) for k in model.HEADS]
    selected.extend((old if correction is None else correction, old, model.base.select(columns["P58"])))
    return np.array([-1 if i is None else i for i in selected], np.int64)


def _one(state, p68, rank, messages, rows, encoder):
    sentences, request = model.local.parse(messages)
    main = model.represent(state.base, sentences, request, rows=rows, encoder=encoder)
    lexical = model.represent(state.lexical, sentences, request, rows=None, encoder=None)
    old = model.local.evidence(sentences, request, main.vectors, main.tokens)
    gates = main.priority @ p68.weights[:-1] + p68.weights[-1]
    columns = [
        model.margin(lexical.matrix if name == "lexical" else main.matrix, state.weights[:, j])
        for j, name in enumerate(model.HEADS)
    ]
    scores = np.column_stack((*columns, gates[:, 0], main.relevance + main.prior, old.rank @ rank))
    indices = _choices(scores)
    candidates = np.stack([
        model.local._routed(main.design.evidence, state.base, i, 0) for i in range(len(sentences))
    ])
    result = model.resolve(state, messages, rows=rows, encoder=encoder)
    previous = model.update.decide(p68, main.design, gates[:, 0])
    for name, decision in (("matched", result), ("P68", previous)):
        index = indices[model.SELECTORS.index(name)]
        if (
            decision.index != (None if index < 0 else int(index))
            or decision.base_index != result.base_index
            or not np.array_equal(decision.logits, np.zeros(2) if index < 0 else candidates[index])
            or not np.array_equal(decision.scores, scores[:, model.SELECTORS.index(name)])
        ):
            raise ValueError("Capture differs from single-request reader")
    return indices, candidates, scores


def forecast(state, messages, *, p68, rank, rows, encoder):
    model.validate(state)
    model.update.validate(p68)
    if (
        encoder is None or not messages or rank.shape != model.local.LAYOUT["rank"]
        or rank.dtype != np.float64 or not np.isfinite(rank).all()
        or any(not np.array_equal(x, p68.base[k]) for k, x in state.base.items())
    ):
        raise ValueError("Invalid shared readers or empty input")
    indices, candidates, scores = zip(*(
        _one(state, p68, rank, m, rows, encoder) for m in messages
    ), strict=True)
    result = {
        "offsets": np.cumsum([0, *map(len, candidates)], dtype=np.int64),
        "indices": np.stack(indices), "candidates": np.vstack(candidates), "scores": np.vstack(scores),
        "digests": digests(messages),
    }
    validate(result)
    return result


def profile(state, prompt, *, rows, encoder):
    encoder.clear()
    calls = encoder.stats()["batches"]
    values, times = [], []
    for _ in range(2):
        start = perf_counter_ns()
        values.append(model.resolve(state, prompt, rows=rows, encoder=encoder))
        times.append(perf_counter_ns() - start)
        if len(values) == 1:
            computed = encoder.stats()["batches"] - calls
    first, second = values
    if (
        computed <= 0 or encoder.stats()["batches"] - calls != computed
        or first.index != second.index or first.base_index != second.base_index
        or not np.array_equal(first.logits, second.logits) or not np.array_equal(first.scores, second.scores)
    ):
        raise ValueError("Cold and cached semantic reads differ")
    return {"cold_ns": times[0], "cached_ns": times[1], "batches": computed}


def validate(audit):
    if set(audit) != set(SCHEMA) or any(type(v) is not np.ndarray for v in audit.values()):
        raise ValueError("Unexpected capture schema")
    offsets, indices, candidates, scores, hashes = (audit[k] for k in SCHEMA)
    n = len(offsets) - 1
    if (
        n <= 0 or offsets.dtype != np.int64 or offsets.shape != (n + 1,) or offsets[0] != 0
        or (np.diff(offsets) <= 0).any() or indices.shape != (n, len(model.SELECTORS))
        or indices.dtype != np.int64 or hashes.shape != (n, 32) or hashes.dtype != np.int8
        or candidates.shape != (offsets[-1], 2) or scores.shape != (offsets[-1], len(model.SELECTORS))
        or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (candidates, scores))
        or not np.array_equal(np.abs(candidates[:, 0]), np.abs(candidates[:, 1]))
    ):
        raise ValueError("Missing, nonfinite or unaligned candidate scores")
    for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        if not np.array_equal(indices[i], _choices(scores[start:stop])):
            raise ValueError("Changed selected support")


def gather(audit, indices):
    lengths = np.diff(audit["offsets"])
    if (
        indices.shape != lengths.shape or indices.dtype != np.int64
        or (indices < -1).any() or (indices >= lengths).any()
    ):
        raise ValueError("Invalid local support index")
    picked = audit["candidates"][audit["offsets"][:-1] + np.maximum(indices, 0)]
    return np.where(indices[:, None] < 0, 0.0, picked)


def edges(audit):
    return {k: gather(audit, column) for k, column in zip(model.SELECTORS, audit["indices"].T, strict=True)}


def _p68_trace(audit):
    out = []
    for i, (start, stop) in enumerate(zip(audit["offsets"][:-1], audit["offsets"][1:], strict=True)):
        scores = audit["scores"][start:stop, model.SELECTORS.index("P68")]
        k = model.update.winner(scores)
        best = scores.max()
        out.append((
            audit["indices"][i, model.SELECTORS.index("P61")], -1 if k is None else k,
            audit["indices"][i, model.SELECTORS.index("P68")], int(best <= 0),
            int(np.count_nonzero(scores == best) > 1),
        ))
    return np.array(out, np.int64)


def paired_table(audit, alignment):
    from scripts.v6_update_choice_capture import blend

    mask = alignment["available"]
    mapping = alignment["prompt"]
    probability = alignment["posterior"]
    if (
        set(alignment) != {"available", "posterior", "prompt"}
        or mask.dtype != np.bool_ or mask.shape != probability.shape or mask.shape[1:-1] != mapping.shape
        or mask.shape[-1] != 2 or probability.dtype != np.float32 or not np.isfinite(probability).all()
        or (probability < 0).any() or (probability > 1).any() or mapping.dtype != np.int64
        or not np.array_equal(np.sort(mapping.ravel()), np.arange(len(audit["indices"])))
    ):
        raise ValueError("Invalid paired recording alignment")
    readers = edges(audit)
    result = {k: blend(alignment, e, mask) for k, e in readers.items()}
    for name, p in (("uniform", np.full_like(probability, 0.5)), ("inverse", 1.0 - probability.astype(np.float64))):
        result[name] = blend(alignment | {"posterior": p}, readers["matched"], mask)
    return result


def paired_alignment(audit, previous, table):
    from scripts import v6_update_choice_capture as prior

    alignment = {k: previous[k] for k in ("prompt", "posterior")} | {"available": table["matched"]["available"]}
    current = paired_table(audit, alignment)
    if any(not np.array_equal(previous[k], audit[k]) for k in ("offsets", "candidates")):
        raise ValueError("Changed P61 candidate endpoints")
    for key, original in ORIGINAL.items():
        left = audit["indices"][:, model.SELECTORS.index(key)]
        right = previous["indices"][:, prior.SELECTORS.index(original)]
        if not np.array_equal(left, right) or any(
            not np.array_equal(current[key][field], table[original][field]) for field in ("available", "margins")
        ):
            raise ValueError("P68, P61 or P58 replay changed")
    return alignment


def transfer_table(audit, alignment):
    from scripts import v6_fresh_transfer as prior

    select = alignment["topic"]
    return {
        name: {k: prior.decide(edge, select, p) for k, p in alignment.items() if k != "topic"}
        for name, edge in edges(audit).items()
    }


def transfer_alignment(audit, messages, cue):
    from scripts import v6_update_transfer as transfer
    from scripts.v6_rav_ratings_data import committed

    prior = transfer.prior
    spec = committed(transfer.PLAN)
    seal = committed(transfer.SEAL)
    older = committed(prior.SEAL)
    plan = committed(prior.PLAN)
    if (
        any(transfer.sha(Path(path)) != pin for path, pin in spec["pins"].items())
        or any(transfer.sha(Path(path)) != pin for path, pin in plan["pins"].items())
        or any(transfer.sha(path) != pin for path, pin in prior.PINS.items())
        or not np.array_equal(audit["digests"], digests(messages))
        or transfer.panel.public_digest() != seal["public"] or seal["public"] != older["public"]
    ):
        raise ValueError("Different public transfer or listener lineage")
    prior.audio.signature()
    features, hard, peak = prior.listen()
    if prior.fingerprint({"views": features}) != older["features"] or peak != older["held_logit_max_error"]:
        raise ValueError("P59 feature mismatch")
    prob = {k: v.reshape(prior.DIMS) for k, v in prior.cue.predict(cue, features).items()}
    matched = prob["matched"]
    prob.update({
        "binary": np.where(matched == 0.5, np.float32(0.5), (matched > 0.5).astype(np.float32)),
        "eight": hard.reshape(prior.DIMS), "neutral": np.zeros_like(matched), "uncertain": np.full_like(matched, 0.5),
    })
    select = prior.topics(messages)
    readers = edges(audit)
    alignment = prob | {"topic": select}
    predictions = transfer_table(audit, alignment)
    if (
        set(prob) != set(spec["method"]["sealed_prior_to_key"]) or prior.fingerprint(prob) != seal["cues"]
        or prior.fingerprint({k: readers[k] for k in ORIGINAL}) != seal["margins"]
        or prior.fingerprint({"indices": _p68_trace(audit), "topic": select}) != seal["routes"]
        or prior.fingerprint({"edges": readers["P58"], "topic": select}) != older["endpoints"]
        or any(
            {k: prior.fingerprint({k: x}) for k, x in predictions[name].items()} != seal["forecasts"][name]
            for name in ORIGINAL
        )
        or any(x.shape != tuple(seal["shape"]) for arm in predictions.values() for x in arm.values())
    ):
        raise ValueError("P71 hearing, routes or predictions failed exact parity")
    return alignment
