from __future__ import annotations

import numpy as np

from scripts import v6_contrast_choice as model
from scripts import v6_factor_choice_capture as capture
from scripts import v6_local_choice as local
from scripts import v6_local_choice_run as previous
from scripts import v6_tone_memory_capture as p49


REMOVED = {
    "without_recency": [7, 8, 10],
    "without_structure": [2, 3, 7, 8, 10, 11],
    "query_only": list(range(4, 12)),
}
SELECTORS = (*model.SELECTORS, "lexical", "p58", *(f"p58_{k}" for k in REMOVED))
ADDITIONAL = ("joint_rank", "query_only", "no_retrieval", "p58_matched")
EXTRA = (*previous.EXTRA, *ADDITIONAL)
AUDIT = ("offsets", "indices", "candidates")
FIELDS = previous.FIELDS | {
    f"{panel}__{arm}__{k}": (panel, arm, k)
    for panel in p49.PANELS for arm in ADDITIONAL for k in p49.FIELDS
}
KEYS = (*FIELDS, *(f"{name}__audit__{k}" for name in p49.PANELS for k in AUDIT))


def _earlier(rank, evidence):
    chosen = {"p58": model.select(evidence.rank @ rank)}
    for name, removed in REMOVED.items():
        ablated = rank.copy()
        ablated[removed] = 0
        chosen["p58_" + name] = model.select(evidence.rank @ ablated)
    return chosen


def _row(primary, lexical, rank, messages, rows):
    sentences, request = local.parse(messages)
    if not sentences or not request:
        raise ValueError("Empty P49 blind prompt")
    x, features, scores = model.encode(primary, sentences, request, rows)
    outputs, selected = model.decisions(primary, x)
    words, _, _ = model.encode(lexical, sentences, request, None)
    selected["lexical"] = model.select(sum(model.components(lexical, words)))
    outputs["lexical"] = local._routed(words.evidence, lexical, selected["lexical"], 0)
    older = local.evidence(sentences, request, features, scores)
    selected.update(_earlier(rank, older))
    outputs["p58_matched"] = local._routed(older, primary, selected["p58"], 0)
    candidates = np.stack([local._routed(x.evidence, primary, i, 0) for i in range(len(sentences))])
    indices = [-1 if selected[k] is None else selected[k] for k in SELECTORS]
    if not np.array_equal(model.endpoints(primary, messages, rows=rows), outputs["matched"]):
        raise ValueError("Panel capture differs from standalone inference")
    return outputs, indices, candidates


def replay(primary, lexical, rank, requests, join, audio, rows):
    values, indices, candidates = zip(*(
        _row(primary, lexical, rank, prompt, rows) for prompt in requests
    ), strict=True)
    audit = {
        "offsets": np.cumsum([0, *map(len, candidates)], dtype=np.int64),
        "indices": np.asarray(indices, np.int64),
        "candidates": np.vstack(candidates),
    }
    validate_audit(audit, len(requests))
    policies = {key: np.stack([v[key] for v in values]) for key in (*capture.choice.MODELS, *EXTRA)}
    inherited = {key: policies[key] for key in capture.choice.MODELS}
    table = capture.scatter(inherited, join, audio)
    for key in EXTRA:
        table[key] = capture.scatter(inherited | {"direct": policies[key]}, join, audio)["direct"]
    return table, audit


def validate_audit(audit, size):
    if set(audit) != set(AUDIT) or any(type(x) is not np.ndarray for x in audit.values()):
        raise ValueError("Expected numeric selection evidence only")
    offsets, indices, pairs = (audit[k] for k in AUDIT)
    if (
        offsets.dtype != np.int64 or offsets.shape != (size + 1,) or offsets[0] != 0
        or (np.diff(offsets) <= 0).any() or indices.dtype != np.int64 or indices.shape != (size, len(SELECTORS))
        or (indices < -1).any() or (indices >= np.diff(offsets)[:, None]).any()
        or pairs.shape != (offsets[-1], 2) or pairs.dtype != np.float64 or not np.isfinite(pairs).all()
        or not np.array_equal(np.abs(pairs[:, 0]), np.abs(pairs[:, 1]))
    ):
        raise ValueError("Invalid blind sentence evidence")


def flatten(panels, audits):
    return {k: panels[name][arm][field] for k, (name, arm, field) in FIELDS.items()} | {
        f"{name}__audit__{k}": audits[name][k] for name in p49.PANELS for k in AUDIT
    }


def unpack(arrays):
    if set(arrays) != set(KEYS):
        raise ValueError("Incomplete P61 capture or unexpected fields")
    panels = previous._unpack({k: arrays[k] for k in previous.FIELDS})
    audits = {}
    for name, table in panels.items():
        audits[name] = {k: arrays[f"{name}__audit__{k}"] for k in AUDIT}
        validate_audit(audits[name], p49.inputs.data.COUNTS[name])
        mask = table["matched"]["available"]
        for arm in ADDITIONAL:
            m, ok = (arrays[f"{name}__{arm}__{k}"] for k in ("margins", "available"))
            if (
                m.dtype != np.float32 or m.shape != (1, *mask.shape)
                or ok.dtype != np.bool_ or not np.array_equal(mask, ok) or m[:, ~mask].any()
                or not np.isfinite(m).all()
            ):
                raise ValueError("Missing or altered P61 controls")
            table[arm] = {"margins": m, "available": ok}
    return panels, audits
