from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts import v6_apply_policy as model
from scripts import v6_apply_policy_data as data


LAMBDA = 0.04
SCALE = 0.1
GROUPS = (
    ("matched", "shuffled_support", "no_contrast"),
    ("lexical",), ("no_nli",), ("no_request",), ("no_topic",), ("p49_only",),
)


@dataclass(frozen=True, slots=True)
class Labels:
    domain: np.ndarray
    style: np.ndarray
    targets: np.ndarray
    salience: np.ndarray
    roles: np.ndarray
    sizes: np.ndarray


def prepare(examples, p68, lexical, rank, *, rows, encoder):
    data.validate(examples)
    n = len(examples)
    width = max(len(row.request) for row in examples)
    sizes = np.array([len(row.sentences) for row in examples], np.int64)
    count = int(sizes.max())
    labels = Labels(
        np.array([r.domain for r in examples]), np.array([r.style for r in examples]),
        np.array([r.target for r in examples]), np.zeros((n, width), bool), np.zeros((n, count, model.ROLES), bool),
        sizes,
    )
    views = [
        model.View(
            np.zeros((n, count, model.RAW)), np.zeros((n, width, model.TOKEN)),
            np.zeros((n, count, width, model.CHANNELS)), np.zeros((n, width), bool),
        ) for _ in range(2)
    ]
    for i, r in enumerate(examples):
        length = len(r.request)
        if r.domain >= 0:
            labels.salience[i, :length] = r.salience
            labels.roles[i, :sizes[i]] = r.roles
        for view, alternative in zip(views, (None, lexical), strict=True):
            item = model.evidence(
                p68, rank, r.sentences, r.request, rows=rows, encoder=encoder, lexical=alternative,
            ).view
            view.raw[i, :sizes[i]] = item.raw[0]
            view.token[i, :length] = item.token[0]
            view.match[i, :sizes[i], :length] = item.match[0]
            view.valid[i, :length] = True
    return views[0], views[1], labels


def ridge(x, y, weight, *, intercept=True):
    if (
        x.ndim != 2 or y.shape != (len(x),) or weight.shape != y.shape
        or not len(x) or not np.isfinite(weight).all() or not (weight > 0).all()
        or not np.isfinite(x).all() or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid P79 weighted regression")
    mass = weight / weight.sum()
    center = mass @ x if intercept else np.zeros(x.shape[1])
    bias = mass @ y if intercept else 0.0
    z = x - center
    scale = np.maximum(SCALE, np.sqrt(mass @ (z * z)))
    z /= scale
    weighted = mass[:, None] * z
    gram = z.T @ weighted + LAMBDA * np.eye(x.shape[1])
    coefficients = np.linalg.solve(gram, weighted.T @ (y - bias)) / scale
    result = np.r_[coefficients, bias - center @ coefficients]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite P79 coefficients")
    return result


def binary(x, selected, positive_mass=0.5):
    if selected.dtype != np.bool_ or selected.shape != (len(x),) or not len(x):
        raise ValueError("Invalid binary supervision")
    positives = int(selected.sum())
    negatives = len(selected) - positives
    if not positives or not negatives:
        return np.r_[np.zeros(x.shape[1]), 1.0 if positives else -1.0]
    weights = np.where(selected, positive_mass / positives, (1 - positive_mass) / negatives)
    return ridge(x, np.where(selected, 1.0, -1.0), weights)


def _aux_fit(view, inputs, labels, train, arm):
    use = train & (labels.domain >= 0)
    if arm == "p49_only":
        return np.zeros(model.SHAPES["span"]), np.zeros(model.SHAPES["role"])
    if not use.any():
        raise ValueError("Missing P79 auxiliary subset")
    span = np.zeros(model.SHAPES["span"])
    if arm not in ("no_request", "no_topic"):
        ok = use[:, None] & view.valid
        span = binary(view.token[ok], labels.salience[ok])
    rows = use[:, None] & (np.arange(inputs.shape[1]) < labels.sizes[:, None])
    x, y = inputs[rows], labels.roles[rows]
    role = np.column_stack([binary(x, target) for target in y.T])
    return span, role


def compose(view, labels, train, arm):
    inputs = model.role_inputs(view)
    span, role = _aux_fit(view, inputs, labels, train, arm)
    salience = model.linear(view.token, span)
    concepts = model.linear(inputs, role)
    if arm != "p49_only":
        for _, _, retained, held in data.folds(labels.domain, labels.style, train):
            token_weights, concept_weights = _aux_fit(view, inputs, labels, retained, arm)
            salience[held] = model.linear(view.token[held], token_weights)
            concepts[held] = model.linear(inputs[held], concept_weights)
    attention = np.clip(0.5 + 0.5 * salience, 0.05, 1) * view.valid
    features = model.combine(view, attention, concepts)
    return features, span, role, salience, concepts


def _shuffle(target, added, train, sizes):
    shuffled = target.copy()
    rng = np.random.Generator(np.random.PCG64(data.SEED))
    for mask in (added, ~added):
        for count in np.unique(sizes[train & mask]):
            use = train & mask & (sizes == count)
            shuffled[use] = rng.permutation(target[use])
    return shuffled


def _mass(added, weights):
    if added.all() or not added.any():
        return weights / weights.sum()
    return np.where(
        added, 0.65 * weights / weights[added].sum(), 0.35 * weights / weights[~added].sum(),
    )


def ranking(features, target, added, train, arm, sizes):
    if (
        not train.any() or len(train) % 2 or not np.array_equal(train[::2], train[1::2])
        or features.ndim != 3 or features.shape[0] != len(train) or features.shape[2] != model.WIDTH
        or target.shape != train.shape or added.shape != train.shape or sizes.shape != train.shape
        or (sizes < 2).any() or (sizes > features.shape[1]).any() or not np.array_equal(sizes[::2], sizes[1::2])
        or (target[train] < -1).any() or (target[train] >= sizes[train]).any()
    ):
        raise ValueError("Invalid P79 evidence panel")
    use = train & (target >= 0)
    if not use.any():
        raise ValueError("No supervised P79 ranking pairs")
    columns = np.arange(features.shape[1])
    valid = use[:, None] & (columns < sizes[:, None])
    correct = columns == target[:, None]
    if arm == "no_contrast":
        i, j = np.nonzero(valid)
        x = features[i, j]
        w = _mass(added[i], np.where(correct[i, j], 0.5, 0.5 / (sizes[i] - 1)))
        y = np.where(correct[i, j], 1.0, -1.0) - model.PRIOR * x[:, model.INCUMBENT]
        return ridge(x, y, w)
    i, j = np.nonzero(valid & ~correct)
    diff = features[i, target[i]] - features[i, j]
    left = np.flatnonzero(use[::2] & use[1::2] & (target[::2] != target[1::2])) * 2
    right = left + 1
    switch = 0.5 * (
        features[left, target[left]] - features[left, target[right]]
        + features[right, target[right]] - features[right, target[left]]
    )
    x = np.vstack((diff, switch))
    source = np.r_[added[i], added[left]]
    mass = _mass(source, np.r_[1.0 / (sizes[i] - 1), np.ones(len(left))])
    return ridge(x, 1 - model.PRIOR * x[:, model.INCUMBENT], mass, intercept=False)


def fit_head(features, labels, train, arm):
    added = labels.domain >= 0
    use = train & ~added if arm == "p49_only" else train
    sizes = labels.sizes
    target = _shuffle(labels.targets, added, train, sizes) if arm == "shuffled_support" else labels.targets
    rank = ranking(features, target, added, use, arm, sizes)
    pooled = np.max(features, axis=1, where=(np.arange(features.shape[1]) < sizes[:, None])[:, :, None], initial=-np.inf)
    presence = binary(pooled[use], target[use] >= 0, 0.8)
    result = np.empty(len(train), np.int64)
    for count in np.unique(sizes):
        rows = sizes == count
        result[rows] = model.choices(*model.score(features[rows, :count], rank, presence))
    return rank, presence, result


def fit_subset(main, lexical, labels, train):
    weights = {k: np.empty((len(model.HEADS), *shape)) for k, shape in model.SHAPES.items()}
    result = np.full((len(train), len(model.HEADS)), -2, dtype=np.int64)
    evidence = {}
    for group in GROUPS:
        arm = group[0]
        view = model.restrict(lexical if arm == "lexical" else main, arm)
        x, span, role, salience, concepts = compose(view, labels, train, arm)
        if arm == "matched":
            evidence = {"span": salience > 0, "role": concepts > 0}
        for name in group:
            j = model.HEADS.index(name)
            weights["span"][j], weights["role"][j] = span, role
            rank, presence, result[:, j] = fit_head(x, labels, train, name)
            weights["rank"][j], weights["presence"][j] = rank, presence
    blind = result[:, model.HEADS.index("no_request")]
    if (result < -1).any() or not np.array_equal(blind[::2], blind[1::2]):
        raise ValueError("Incomplete P79 predictions or query leakage into request-blind control")
    return weights, result, evidence


def _counts(y, selected):
    if not len(y) or y.shape != selected.shape or len(y) % 2:
        raise ValueError("Incomplete training contrasts")
    available = y >= 0
    pairs = (selected == y).reshape(-1, 2).all(axis=1)
    switch = (y[::2] != y[1::2]) & available[::2] & available[1::2]
    return {
        "n": len(y), "correct": int((selected == y).sum()),
        "selected": int((selected >= 0).sum()), "eligible": int(available.sum()),
        "false_select": int(((selected >= 0) & ~available).sum()),
        "both": int(pairs.sum()), "different": int(switch.sum()), "both_different": int(pairs[switch].sum()),
    }


def _binary_counts(y, predictions):
    return {
        "n": int(y.size), "positives": int(y.sum()), "correct": int((y == predictions).sum()),
        "true_positive": int((y & predictions).sum()), "false_positive": int((~y & predictions).sum()),
    }


def _separation(examples, fit, held):
    def units(mask):
        rows = [examples[i] for i in np.flatnonzero(mask)]
        return {r.request for r in rows}, {s for r in rows for s in r.sentences}

    training, training_facts = units(fit)
    validation, validation_facts = units(held)
    if training & validation or training_facts & validation_facts:
        raise ValueError("Reused added wording across P79 train and transfer folds")
    return {
        "train_added": int(fit.sum()), "train_requests": len(training), "test_requests": len(validation),
        "train_clauses": len(training_facts), "test_clauses": len(validation_facts),
        "shared_requests": 0, "shared_clauses": 0,
    }


def crossfit(examples, main, lexical, labels):
    added = labels.domain >= 0
    all_rows = np.ones(len(examples), bool)
    oof = np.full((len(examples), len(model.HEADS)), -2, dtype=np.int64)
    salience = np.zeros_like(labels.salience)
    concepts = np.zeros_like(labels.roles)
    folds = {}
    for d, s, train, test in data.folds(labels.domain, labels.style, all_rows):
        divided = _separation(examples, train & added, test)
        _, selected, aux = fit_subset(main, lexical, labels, train)
        oof[test], salience[test], concepts[test] = selected[test], aux["span"][test], aux["role"][test]
        folds[f"{d}_{s}"] = _counts(labels.targets[test], oof[test, 0]) | divided
    if (
        len(folds) != 9 or not np.all(oof[~added] == -2)
        or (oof[added] < -1).any() or (oof[added] > 2).any()
    ):
        raise ValueError("Missing P79 held diagnostics")
    params, fitted, _ = fit_subset(main, lexical, labels, all_rows)
    truth = labels.targets
    kinds = np.array([r.kind for r in examples])
    alias = (labels.style + labels.domain) % 2 == 1
    subsets = {"literal": added & ~alias, "alias": added & alias}
    subsets.update({kind: kinds == kind for kind in data.LAYOUTS})
    tokens = main.valid & added[:, None]
    report = {
        "out_of_fold": {
            arm: _counts(truth[added], oof[added, j]) for j, arm in enumerate(model.HEADS)
        },
        "folds": folds,
        "contrasts": {key: _counts(truth[use], oof[use, 0]) for key, use in subsets.items()},
        "topic_tokens": _binary_counts(labels.salience[tokens], salience[tokens]),
        "roles": {
            name: _binary_counts(labels.roles[added, :3, j], concepts[added, :3, j])
            for j, name in enumerate(("active", "subject", "change", "broad", "contingent"))
        },
        "original_resubstitution": {
            arm: _counts(truth[~added], fitted[~added, j]) for j, arm in enumerate(model.HEADS)
        },
    }
    return params | {"out_of_fold": oof[added]}, report


def learn(p68, lexical, rank, *, rows, encoder):
    examples = data.training()
    main, words, labels = prepare(examples, p68, lexical, rank, rows=rows, encoder=encoder)
    arrays, report = crossfit(examples, main, words, labels)
    params = {k: arrays[k] for k in model.SHAPES}
    model.validate(model.State(p68, lexical, rank, params))
    return arrays, report
