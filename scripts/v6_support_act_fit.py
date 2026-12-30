from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from time import perf_counter_ns

import numpy as np

from scripts import v6_conditioned_act as policy
from scripts import v6_conditioned_act_data as original
from scripts import v6_semantic_act_data as p70
from scripts import v6_support_act as model
from scripts.v6_reasoning_acts_inputs import digest
from scripts.v6_semantic_act_encoder import rss


@dataclass(frozen=True, slots=True)
class Examples:
    histories: tuple
    local: tuple
    factors: np.ndarray
    contrasts: dict


def supervision(panel):
    grouped = defaultdict(dict)
    histories, local = [], []
    for i, row in enumerate(panel.messages):
        query, (history, evidence) = model.p70.views(row)
        histories.append(history)
        local.append(evidence)
        key = int(panel.intervention[i]), query
        mode = int(panel.mode[i])
        if not evidence or mode in grouped[key]:
            raise ValueError("Missing evidence or duplicated training condition")
        grouped[key][mode] = i
    facts = np.ones((len(histories), 2), np.int64)
    contrasts = {}
    for (bundle, _), cells in grouped.items():
        if set(cells) != {0, 1, 2}:
            raise ValueError("Missing training intervention")
        ids = [cells[m] for m in range(3)]
        if len({local[i] for i in ids}) != 1 or len(set(panel.component[ids])) != 1:
            raise ValueError("Training mode changed the item evidence")
        record = tuple(histories[i] for i in ids)
        if contrasts.setdefault(bundle, record) != record:
            raise ValueError("Training query changed the prior")
        question = int(panel.actions[ids[0], 1])
        if question not in (0, 1) or int(panel.actions[ids[1], 1]) != 1 - question:
            raise ValueError("Expected opposing training questions")
        if question == 1:
            facts[ids, int(panel.component[ids[0]])] = 0
    if 6 * len(contrasts) != len(histories):
        raise ValueError("Expected two queries and three modes per intervention")
    return Examples(tuple(histories), tuple(local), facts, contrasts)


def units(contrasts, bundles):
    labels = defaultdict(set)
    for bundle in sorted(bundles):
        direct, inverse, override = map(set, contrasts[bundle])
        for sentence in direct | inverse | override:
            labels[sentence]
        for mode, changes in enumerate((direct - inverse, inverse - direct, override - direct - inverse)):
            if not changes:
                raise ValueError("Indistinguishable training instructions")
            for text in changes:
                labels[text].add(mode)
    if any(len(k) > 1 for k in labels.values()):
        raise ValueError("Inconsistent sentence-level supervision")
    return {text: next(iter(k), 3) for text, k in sorted(labels.items())}


def recombine(examples):
    by_state = defaultdict(set)
    for bag, target in examples:
        by_state[target].add(bag)
    result = set()
    for clear, first, second in product(by_state[1, 1], by_state[0, 1], by_state[1, 0]):
        if len(clear) < 2 or not len(clear) == len(first) == len(second):
            continue
        edits = [[i for i, (a, b) in enumerate(zip(clear, other, strict=True)) if a != b] for other in (first, second)]
        if not all(len(indices) == 1 for indices in edits) or edits[0] == edits[1]:
            continue
        a, b = edits[0][0], edits[1][0]
        for left, right in product((0, 1), repeat=2):
            bag = list(clear)
            if not left:
                bag[a] = first[a]
            if not right:
                bag[b] = second[b]
            result.add((tuple(bag), (left, right)))
            result.add((tuple(reversed(bag)), (left, right)))
    return result


def evidence(panel, examples, mask):
    observed = defaultdict(set)
    for i in np.flatnonzero(mask):
        observed[int(panel.fact[i])].add((examples.local[i], tuple(examples.factors[i])))
    original_rows = set().union(*observed.values())
    extra = set().union(*(recombine(values) for values in observed.values()))
    rows = original_rows | extra
    if len({u for u, _ in rows}) != len(rows):
        raise ValueError("Local claim has contradictory factor labels")
    return sorted(rows), sorted(extra)


def emissions(mode, factors, actions):
    table = np.zeros((3, 2, 3, 4))
    np.add.at(table, (mode, factors.prod(axis=1)), np.eye(4)[actions])
    if not ((table > 0).sum(axis=-1) == 1).all():
        raise ValueError("P70 labels do not identify a deterministic conditional action")
    return (table > 0).astype(np.float64)


def ridge(x, labels, size, random=None):
    if len(x) != len(labels) or not np.isfinite(x).all() or set(labels) != set(range(size)):
        raise ValueError("Nonfinite inputs or incomplete concept classes")
    labels = labels if random is None else random.permutation(labels)
    weights = 1 / (size * np.bincount(labels)[labels])
    mean = weights @ x
    z = x - mean
    scale = np.maximum(np.sqrt(weights @ (z * z)), 0.05) * np.sqrt(z.shape[1])
    z /= scale
    weighted = z.T * weights
    slope = np.linalg.solve(weighted @ z + 0.03 * np.eye(len(mean)), weighted @ np.eye(size)[labels])
    slope /= scale[:, None]
    return np.vstack((slope, 1.0 / size - mean @ slope))


def fit_heads(inputs, labels, facts, arm):
    random = np.random.Generator(np.random.PCG64(7801)) if arm == "shuffled" else None
    role, polarity = (np.stack(values) for values in zip(*(inputs.unit(u) for u in labels), strict=True))
    target = np.array(list(labels.values()))
    ordinary = target < 2
    local = np.stack([inputs.local(bag) for bag, _ in facts])
    state = np.asarray([bits for _, bits in facts], np.int64)
    heads = {
        "role": ridge(role, np.maximum(target - 1, 0), 3, random),
        "direction": ridge(polarity[ordinary], target[ordinary], 2, random),
        "requirement": ridge(local.reshape(-1, model.EVIDENCE), state.ravel(), 2, random),
    }
    result = {arm + "." + k: v for k, v in heads.items()}
    if arm == "factor":
        result["collapsed"] = ridge(local.reshape(len(local), -1), state.prod(axis=1), 2)
    return result


def subset(panel, examples, train, features):
    bundles = set(panel.intervention[train])
    if set(panel.intervention[~train]) & bundles:
        raise ValueError("Partial training intervention")
    labels = units(examples.contrasts, bundles)
    facts, extra = evidence(panel, examples, train)
    table = emissions(panel.mode[train], examples.factors[train], panel.actions[train])
    state = {"emissions": table}
    for arm in model.FITTED:
        state.update(fit_heads(features[arm == "lexical"], labels, facts, arm))
    model.validate(state)
    return state, {"units": len(labels), "fact_bags": len(facts), "recombined": len(extra)}


def describe(readings, decisions, truth, modes, action, twin, mask):
    result = {}
    if not np.array_equal(mask[twin], mask):
        raise ValueError("Mismatched training pair population")
    for arm, prediction in decisions.items():
        good = (prediction == action).all(axis=1)
        row = {
            "act_hits": (prediction[mask] == action[mask]).sum(axis=0).tolist(),
            "strict3": int(good[mask].sum()),
            "strict_pair": int((good & good[twin] & mask).sum() // 2),
            "ties": int((prediction[mask] < 0).sum()),
        }
        if arm == "factor":
            p, q = readings[:, :3], readings[:, 3:]
            answer = policy.choose(np.stack([1 - q, q], axis=-1))
            valid = (answer == truth)
            row.update(
                mode=int((policy.choose(p)[mask] == modes[mask]).sum()),
                factors=valid[mask].sum(axis=0).tolist(),
                joint=int(valid[mask].all(axis=-1).sum()),
            )
        result[arm] = row
    return {"n": int(mask.sum()), "pairs": int(mask.sum() // 2), "arms": result}


def held_compositions(state, features, rows):
    scores = np.stack([model.read_facts(state, "factor", features.local(bag)) for bag, _ in rows])
    expected = np.array([bits for _, bits in rows], np.int64)
    recovered = policy.choose(np.stack([1 - scores, scores], axis=-1))
    p = scores.prod(axis=1)
    ready = policy.choose(np.stack([1 - p, p], axis=-1))
    mask = expected.sum(axis=1) == 0
    return {
        "rows": len(rows),
        "both_absent": int(mask.sum()),
        "both_absent_joint_correct": int((recovered[mask] == expected[mask]).all(axis=1).sum()),
        "both_components_correct": int((recovered == expected).all(axis=1).sum()),
        "ready_correct": int((ready == expected.prod(axis=1)).sum()),
    }


def fit(panel, encoder):
    n = len(panel.messages)
    if n != 5328 or len(set(panel.messages)) != n:
        raise ValueError("Expected the complete P70 training grid")
    teaching = supervision(panel)
    features = model.Features(encoder), model.Features(model.p70.lexical)
    oof = {name: np.full((n, 3), -3, np.int8) for name in model.ARMS}
    concepts = np.full((n, 5), np.nan)
    folds, compositional = [], []
    for pair, excluded, train, held in p70.folds(panel):
        state, _ = subset(panel, teaching, train, features)
        if np.isfinite(concepts[held]).any():
            raise ValueError("Overlapping folds")
        for i in np.flatnonzero(held):
            reading, arms = model.predict_all(state, panel.messages[i], *features)
            concepts[i] = np.concatenate((reading.mode, reading.facts))
            for name, table in arms.items():
                oof[name][i] = policy.choose(table)
        folds.append(digest({"train": train, "held": held}))
        if len(excluded) == 1:
            _, extra = evidence(panel, teaching, held)
            if extra:
                compositional.append({"pair": int(pair), "style": int(excluded[0]), **held_compositions(state, features[0], extra)})
        rss()
    if (
        len(folds) != 66 or not np.isfinite(concepts).all() or any((x == -3).any() for x in oof.values())
        or not compositional or any(not x["both_absent"] for x in compositional)
    ):
        raise ValueError("Incomplete P70 or component generalization checks")
    all_rows = np.ones(n, np.bool_)
    state, support = subset(panel, teaching, all_rows, features)
    twin = original.counterparts(panel.messages)
    report = {
        "training": digest({
            "identities": original.identities(panel.messages), "actions": panel.actions,
            "modes": panel.mode, "factors": teaching.factors,
        }),
        "folds": folds,
        "observations": support,
        "held_compositions": compositional,
        "state_bytes": sum(v.nbytes for v in state.values()),
        "oof": {k: describe(concepts, oof, teaching.factors, panel.mode, panel.actions, twin, mask)
                for k, mask in (("all", all_rows), ("original", panel.base), ("augmented", ~panel.base))},
    }
    arrays = {**state, "oof.concepts": concepts, **{"oof." + k: v for k, v in oof.items()}}
    return arrays, report


def profile(panel, arrays, encoder):
    state = {k: v for k, v in arrays.items() if not k.startswith("oof.")}
    cold, warm = [], []
    for i in (0, 144, 1872, 4176):
        encoder.clear()
        start = perf_counter_ns()
        initial = model.predict(state, panel.messages[i], encoder)
        middle = perf_counter_ns()
        cached = model.predict(state, panel.messages[i], encoder)
        end = perf_counter_ns()
        if not np.array_equal(initial, cached):
            raise ValueError("Changing unit cache altered a training prediction")
        cold.append(middle - start)
        warm.append(end - middle)
    return {"cold_ns": cold, "warm_ns": warm}
