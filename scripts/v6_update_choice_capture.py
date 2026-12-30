from __future__ import annotations

import numpy as np

from scripts import v6_contrast_choice as base
from scripts import v6_contrast_choice_capture as previous
from scripts import v6_factor_choice_capture as controls
from scripts import v6_local_choice as local
from scripts import v6_tone_memory_capture as p49
from scripts import v6_update_choice as model


SELECTORS = (
    *model.GATES, "no_request", "last_only", "update_last", "p61_matched", "p58_matched", "lexical",
)
EXTRA = (*model.GATES[1:], "last_only", "update_last", "p61_matched")
AUDIT = ("offsets", "indices", "candidates", "scores", "components", "endpoints", "posterior", "prompt")
FIELDS = previous.FIELDS | {
    f"{panel}__{arm}__{k}": (panel, arm, k)
    for panel in p49.PANELS for arm in EXTRA for k in p49.FIELDS
}
KEYS = (*FIELDS, *(f"{name}__audit__{k}" for name in p49.PANELS for k in AUDIT))


def _choices(components, gates, older, lexical):
    query, prior = components.T
    original = base.select(query + prior)
    choices = {}
    for name, scores in zip(model.GATES, gates.T, strict=True):
        update = model.winner(scores)
        choices[name] = original if update is None else update
    last = len(gates) - 1
    shared = model.winner(gates[:, 0])
    return choices | {
        "no_request": base.select(prior) if shared is None else shared,
        "last_only": last, "update_last": original if shared is None else last,
        "p61_matched": original, "p58_matched": older, "lexical": lexical,
    }


def _row(primary, lexical, messages, rows, reference):
    sentences, request = local.parse(messages)
    x, gates = model.encode(primary, sentences, request, rows)
    components = np.column_stack(base.components(primary.base, x))
    words, word_gates = model.encode(lexical, sentences, request, None)
    baseline = model.decide(lexical, words, word_gates[:, 0])
    older = reference[previous.SELECTORS.index("p58")]
    choices = _choices(components, gates, None if older < 0 else int(older), baseline.index)
    indices = [-1 if choices[k] is None else choices[k] for k in SELECTORS]
    if indices[SELECTORS.index("p61_matched")] != reference[previous.SELECTORS.index("matched")]:
        raise ValueError("Different P61 sentence")
    e = x.evidence
    outputs = {k: local._routed(e, primary.base, index, 0) for k, index in choices.items() if k != "lexical"}
    outputs["lexical"] = baseline.logits
    best = choices["matched"]
    outputs["permuted_text"] = local._routed(e, primary.base, best, 1)
    outputs["direct"] = np.zeros(2)
    outputs["no_binding"] = np.zeros(2)
    if best is not None:
        outputs["direct"] = np.concatenate((e.shared[best], e.binding[best])) @ primary.base["direct"]
        outputs["no_binding"] = np.full(2, e.shared[best] @ primary.base["shared"][:, 0])
    result = model.resolve(primary, messages, rows=rows)
    if (
        best != result.index or choices["p61_matched"] != result.base_index
        or not np.array_equal(result.logits, outputs["matched"]) or not np.array_equal(result.scores, gates[:, 0])
    ):
        raise ValueError("Standalone reader differs from capture")
    return outputs, indices, np.column_stack((gates, word_gates[:, 0])), components


def _grid(join, audio):
    slots = join["slots"]
    present = slots >= 0
    records = join["audio"][slots[present]]
    posterior = np.zeros(slots.shape, np.float32)
    posterior[present] = audio["matched"][0][records]
    prompt = np.full(slots.shape, -1, np.int64)
    prompt[present] = join["text"][slots[present]]
    mapping = prompt.max(axis=(0, -1))
    expected = np.broadcast_to(mapping[..., None], slots.shape)
    if (mapping < 0).any() or not np.array_equal(expected[present], prompt[present]):
        raise ValueError("Blind prompt alignment differs across actors or deliveries")
    return mapping, posterior


def blend(audit, endpoints, available):
    grid = endpoints[audit["prompt"]][None, ..., None, :]
    margins = controls.choice.mix(np.broadcast_to(grid, (*available.shape, 2)), audit["posterior"])
    margins[~available] = 0
    return {"available": available, "margins": margins[None]}


def replay(primary, lexical, requests, join, audio, rows, prior, evidence):
    outputs, indices, scores, components = zip(*(
        _row(primary, lexical, messages, rows, reference)
        for messages, reference in zip(requests, evidence["indices"], strict=True)
    ), strict=True)
    mapping, posterior = _grid(join, audio)
    endpoints = {key: np.stack([output[key] for output in outputs]) for key in outputs[0]}
    audit = {
        "offsets": evidence["offsets"], "indices": np.asarray(indices, np.int64),
        "candidates": evidence["candidates"], "scores": np.vstack(scores), "components": np.vstack(components),
        "endpoints": np.stack([endpoints[k] for k in SELECTORS], axis=1), "posterior": posterior, "prompt": mapping,
    }
    table = controls.scatter({k: endpoints[k] for k in controls.choice.MODELS}, join, audio)
    available = table["matched"]["available"]
    for key in ("joint_rank", "query_only", "no_retrieval", "p58_matched"):
        table[key] = prior[key]
    table["p61_matched"] = prior["matched"]
    for key in (*SELECTORS, "no_binding"):
        if key not in table:
            table[key] = blend(audit, endpoints[key], available)
    validate_audit(audit, table)
    return table, audit


def validate_audit(audit, table):
    mask = table["matched"]["available"]
    n = int(np.prod(mask.shape[1:-1]))
    if set(audit) != set(AUDIT) or any(type(x) is not np.ndarray for x in audit.values()):
        raise ValueError("Unexpected capture schema")
    offsets, indices, pairs, scores, components, endpoints, posterior, grid = (audit[k] for k in AUDIT)
    k = len(SELECTORS)
    if (
        offsets.dtype != np.int64 or offsets.shape != (n + 1,) or offsets[0] != 0
        or (np.diff(offsets) <= 0).any() or indices.dtype != np.int64 or indices.shape != (n, k)
        or (indices < -1).any() or (indices >= np.diff(offsets)[:, None]).any()
        or grid.dtype != np.int64 or grid.shape != mask.shape[1:-1]
        or not np.array_equal(np.sort(grid.ravel()), np.arange(n))
        or posterior.shape != mask.shape or posterior.dtype != np.float32
        or not np.isfinite(posterior).all() or (posterior < 0).any() or (posterior > 1).any()
        or pairs.shape != (offsets[-1], 2) or scores.shape != (offsets[-1], len(model.GATES) + 1)
        or components.shape != (offsets[-1], 2) or endpoints.shape != (n, k, 2)
        or any(x.dtype != np.float64 or not np.isfinite(x).all() for x in (pairs, scores, components, endpoints))
        or any(not np.array_equal(np.abs(x[..., 0]), np.abs(x[..., 1])) for x in (pairs, endpoints))
    ):
        raise ValueError("Invalid selection audit")
    for i in range(n):
        section = slice(offsets[i], offsets[i + 1])
        row = dict(zip(SELECTORS, indices[i].tolist(), strict=True))
        expected = _choices(components[section], scores[section, :-1], row["p58_matched"], row["lexical"])
        if row != {key: -1 if value is None else value for key, value in expected.items()}:
            raise ValueError("Stored index disagrees with learned selection")
    for j, arm in enumerate(SELECTORS):
        index = indices[:, j]
        selected = endpoints[:, j]
        if arm != "lexical":
            candidate = pairs[offsets[:-1] + np.maximum(index, 0)]
            if not np.array_equal(np.where(index[:, None] >= 0, candidate, 0.0), selected):
                raise ValueError("Selected sentence disagrees with common action head")
        if selected[index < 0].any() or not np.array_equal(blend(audit, selected, mask)["margins"], table[arm]["margins"]):
            raise ValueError("Selected endpoints or delivery changed")


def flatten(panels, audits):
    return {k: panels[name][arm][field] for k, (name, arm, field) in FIELDS.items()} | {
        f"{name}__audit__{k}": audits[name][k] for name in p49.PANELS for k in AUDIT
    }


def unpack(arrays):
    if set(arrays) != set(KEYS):
        raise ValueError("Incomplete P68 capture or unexpected fields")
    panels = controls.unpack({k: arrays[k] for k in controls.FIELDS})
    audits = {}
    for name, table in panels.items():
        audits[name] = {k: arrays[f"{name}__audit__{k}"] for k in AUDIT}
        mask = table["matched"]["available"]
        for arm in (*previous.EXTRA, *EXTRA):
            m, ok = (arrays[f"{name}__{arm}__{k}"] for k in p49.FIELDS)
            if (
                m.dtype != np.float32 or m.shape != (1, *mask.shape) or ok.dtype != np.bool_
                or not np.array_equal(mask, ok) or m[:, ~mask].any() or not np.isfinite(m).all()
            ):
                raise ValueError("Unexpected P68 arm or mask")
            table[arm] = {"margins": m, "available": ok}
        validate_audit(audits[name], table)
    return panels, audits
