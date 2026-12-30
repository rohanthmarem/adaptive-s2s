from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from time import perf_counter_ns

import numpy as np

from scripts import v6_conditioned_act as p60
from scripts import v6_conditioned_act_data as original
from scripts import v6_semantic_act as reader
from scripts import v6_semantic_act_data as data
from scripts.v6_reasoning_acts_inputs import digest
from scripts.v6_semantic_act_encoder import rss


def _rows(panel, mask):
    return tuple(panel.messages[i] for i in np.flatnonzero(mask))


def partition(panel):
    banks = reader.references(_rows(panel, panel.base))
    splits = []
    checks = []
    for pair, excluded, train, test in data.folds(panel):
        if reader.references(_rows(panel, train & panel.base)) != banks:
            raise ValueError("Training reference bank depends on an excluded query")
        splits.append((pair, train, test))
        checks.append({
            "pair": pair, "excluded_styles": excluded,
            "train": int(train.sum()), "held": int(test.sum()),
            "masks": digest({"train": train, "held": test}),
        })
    if len(splits) != 66:
        raise ValueError("Incorrect fold count")
    return banks, splits, checks


def represent(panel, banks, encoder):
    matrices = []
    for engine in (encoder, lru_cache(maxsize=4096)(reader.lexical)):
        rows = np.empty((len(panel.messages), 2, reader.WIDTH), np.float64)
        cache = {}
        for i, messages in enumerate(panel.messages):
            _, parts = reader.views(messages)
            if not parts[1]:
                raise ValueError("Missing literal training evidence")
            for k, units in enumerate(parts):
                key = (k, units)
                if key not in cache:
                    cache[key] = reader.pooled(units, banks[k], engine)
                rows[i, k] = cache[key]
            if i % 256 == 0:
                rss()
        matrices.append(rows)
    return tuple(matrices)


def _original(panel, train):
    base = train & panel.base
    return p60.fit(_rows(panel, base), panel.actions[base])


def _heads(panel, train, semantic, lexical):
    original_count = int((train & panel.base).sum())
    augmented_count = int((train & ~panel.base).sum())
    if not original_count or not augmented_count or augmented_count % original_count:
        raise ValueError("Incomplete augmented training crosses")
    mass = np.where(panel.base[train], 1.0, original_count / augmented_count)
    for arm in ("semantic", "additive", "lexical"):
        x = lexical if arm == "lexical" else semantic
        state = reader.fit_head(x[train], panel.actions[train], mass, product=arm != "additive")
        yield arm, state, x


def _reference_heads(panel, train, semantic):
    base = train & panel.base
    return (
        reader.fit_head(semantic[base], panel.actions[base], np.ones(int(base.sum()))),
        _original(panel, train),
    )


def fit(panel, encoder):
    banks, splits, _ = partition(panel)
    semantic, lexical = represent(panel, banks, encoder)
    n = len(panel.messages)
    forecasts = {name: np.full((n, 3, 4), np.nan) for name in reader.ARMS}
    controls = {}
    for pair, train, test in splits:
        if pair not in controls:
            controls[pair] = _reference_heads(panel, train, semantic)
        original_only, baseline = controls[pair]
        forecasts["original_only"][test] = reader.apply_head(original_only, semantic[test])
        forecasts["p60"][test] = p60.predict(baseline, _rows(panel, test))["product"]
        for name, head, x in _heads(panel, train, semantic, lexical):
            forecasts[name][test] = reader.apply_head(head, x[test], product=name != "additive")
        rss()
    all_train = np.ones(n, bool)
    heads = {name: state for name, state, _ in _heads(panel, all_train, semantic, lexical)}
    heads["original_only"], heads["p60"] = _reference_heads(panel, all_train, semantic)
    state = {f"{arm}.{name}": arr for arm, block in heads.items() for name, arr in block.items()}
    state["references"] = reader.pack_banks(banks)
    validate(state, forecasts, n)
    return state, forecasts


def _baseline_dimensions(baseline):
    dims = {}
    lengths = []
    for key in ("history", "local"):
        name = key + ".vocabulary"
        arr = baseline[name]
        if arr.ndim != 1 or arr.dtype != np.uint8:
            raise ValueError("Invalid P60 vocabulary type")
        terms = json.loads(arr.tobytes())
        if not isinstance(terms, list) or not terms or any(
            not isinstance(term, list) or len(term) not in (1, 2)
            or any(not isinstance(word, str) or not word for word in term)
            for term in terms
        ):
            raise ValueError("Invalid P60 vocabulary")
        lengths.append(len(terms))
        dims[name] = arr.shape
        dims[key + ".mean"] = dims[key + ".scale"] = (len(terms),)
    h, q = lengths
    dims["product.weights"] = (1 + h + q + h * q, 12)
    dims["additive.weights"] = (1 + h + q, 12)
    dims["history_only.weights"] = (1 + h, 12)
    dims["local_only.weights"] = (1 + q, 12)
    return dims


def validate(state, forecasts, n):
    reader.unpack_banks(state["references"])
    expected = {"references"}
    for arm in reader.ARMS:
        block = reader.head(state, arm)
        width = 1 + 2 * reader.WIDTH if arm == "additive" else (1 + reader.WIDTH) ** 2
        dims = _baseline_dimensions(block) if arm == "p60" else {
            "mean": (2, reader.WIDTH), "scale": (2, reader.WIDTH), "weight": (width, 12),
        }
        for name, shape in dims.items():
            expected.add(arm + "." + name)
            v = block[name]
            dtype = np.uint8 if name.endswith(".vocabulary") else np.float64
            if v.shape != shape or v.dtype != dtype or not np.isfinite(v).all():
                raise ValueError("Malformed P70 head")
            if name.endswith("scale") and (v <= 0).any():
                raise ValueError("Invalid feature scale")
    if set(state) != expected or set(forecasts) != set(reader.ARMS):
        raise ValueError("Unexpected P70 state or forecast fields")
    for x in forecasts.values():
        if (
            x.shape != (n, 3, 4) or x.dtype != np.float64 or not np.isfinite(x).all()
            or (x < 0).any() or (x > 1).any()
            or not np.allclose(x.sum(axis=-1), 1.0, atol=1e-12, rtol=0)
        ):
            raise ValueError("Incomplete action distributions")


def _twins(panel):
    groups = defaultdict(list)
    for i, turns in enumerate(panel.messages):
        groups[turns[:-1]].append(i)
    if any(len(group) != 2 for group in groups.values()):
        raise ValueError("Every training history needs exactly two queries")
    twins = np.array(list(groups.values()), np.int64)
    same = panel.mode[twins[:, 0]] == panel.mode[twins[:, 1]]
    if not same.all() or any(panel.messages[a][-1] == panel.messages[b][-1] for a, b in twins):
        raise ValueError("Invalid matched query intervention")
    return twins


def _measures(table, targets, twins):
    chosen = p60.choose(table)
    correct = chosen == targets
    a, b = twins.T
    need_change = targets[a, 1] != targets[b, 1]
    observed = chosen[:, 1]
    switched = (observed[a] != observed[b]) & (observed[a] >= 0) & (observed[b] >= 0)
    both = correct[a, 1] & correct[b, 1]
    return {
        "rows": len(chosen), "correct": int(correct.sum()),
        "by_act": correct.sum(axis=0).tolist(), "tables": int(correct.all(axis=1).sum()),
        "ties": int((chosen < 0).sum()), "pairs": len(twins),
        "required_changes": int(need_change.sum()),
        "both_correct_change": int((both & need_change).sum()),
        "both_correct_keep": int((both & ~need_change).sum()),
        "false_change": int((switched & ~need_change).sum()),
        "six_correct": int(correct[twins].all(axis=(1, 2)).sum()),
    }


def _interventions(panel, forecasts, selections):
    queries = np.array([turns[-1][1] for turns in panel.messages])
    index = np.lexsort((queries, panel.mode, panel.intervention)).reshape(-1, 3, 2)
    targets = panel.actions[index]
    if (
        len(index) != 888
        or not (panel.intervention[index] == np.arange(len(index))[:, None, None]).all()
        or not (panel.mode[index] == np.arange(3)[None, :, None]).all()
        or not (queries[index] == queries[index[:, :1]]).all()
        or not (targets[:, 0, :, 1] == targets[:, 1, ::-1, 1]).all()
        or (targets[:, 0, :, 1] == targets[:, 1, :, 1]).any()
        or not (targets[:, 2] == targets[:, 2, :1, :1]).all()
    ):
        raise ValueError("Missing or inconsistent matched polarity interventions")
    results = {}
    for name, mask in selections.items():
        active = mask[index]
        if not (active == active[:, :1, :1]).all():
            raise ValueError("Incomplete six-message intervention")
        selected = active[:, 0, 0]
        group = index[selected]
        results[name] = {}
        for arm, tables in sorted(forecasts.items()):
            correct = p60.choose(tables[group]) == targets[selected]
            results[name][arm] = {
                "sets": len(group),
                "four_questions": int(correct[:, :2, :, 1].all(axis=(1, 2)).sum()),
                "six_override": int(correct[:, 2].all(axis=(1, 2)).sum()),
                "all_eighteen": int(correct.all(axis=(1, 2, 3)).sum()),
            }
    return results


def audit(panel, state, forecasts):
    validate(state, forecasts, len(panel.messages))
    banks, _, checks = partition(panel)
    if banks != reader.unpack_banks(state["references"]):
        raise ValueError("Changed reference bank")
    selections = {
        "all": np.ones(len(panel.messages), bool),
        "original": panel.base, "augmented": ~panel.base,
        "within_new_style": ~panel.base & (panel.instruction == panel.fact),
        "mixed_new_styles": panel.instruction != panel.fact,
    }
    interventions = _interventions(panel, forecasts, selections)
    for field in ("pair", "instruction", "fact", "component", "reversed", "mode"):
        values = getattr(panel, field)
        selections.update({f"{field}_{i}": values == i for i in np.unique(values)})
    twins = _twins(panel)
    outcomes = {}
    for name, mask in selections.items():
        matched = mask[twins]
        if not (matched[:, 0] == matched[:, 1]).all():
            raise ValueError("Slice separates matched queries")
        remap = np.cumsum(mask) - 1
        indices = remap[twins[matched[:, 0]]]
        outcomes[name] = {
            arm: _measures(table[mask], panel.actions[mask], indices)
            for arm, table in sorted(forecasts.items())
        }
    records = {"id": original.identities(panel.messages), "target": panel.actions}
    return {
        "training": digest(records), "folds": checks, "arms": original.diagnostics(forecasts, panel.actions),
        "oof": digest(forecasts), "paired": outcomes,
        "interventions": interventions,
        "order": {
            "component": ["missing_approval", "missing_review"], "mode": ["direct", "negated", "override"],
            "reversed": ["lexicographic", "reverse_lexicographic"],
        },
        "state": digest(state), "state_bytes": sum(value.nbytes for value in state.values()),
    }


def costs(panel, state, encoder):
    cold, warm = [], []
    for messages in _rows(panel, panel.base)[:12]:
        encoder.clear()
        start = perf_counter_ns()
        first = reader.predict(state, messages, encoder)
        mid = perf_counter_ns()
        repeat = reader.predict(state, messages, encoder)
        end = perf_counter_ns()
        if not np.array_equal(first, repeat):
            raise ValueError("Cold and warm decisions differ")
        cold.append(mid - start)
        warm.append(end - mid)
    if len(cold) != 12:
        raise ValueError("Incomplete cost panel")
    return {"cold_ns": cold, "warm_ns": warm}
