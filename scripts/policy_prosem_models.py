import numpy as np

from scripts.policy_prosem import LABELS
from scripts.policy_prosem_features import VIEWS

RECIPES = ("kernel", "balanced", "forest", "blend")
FOREST_SEED = 271229
REGULARIZATION = {"kernel": (.35, .5), "balanced": (.8, 1.)}
CLASSES = len(LABELS)


def combine(row, arm):
    return np.concatenate([row[key] for key in VIEWS[arm]])


def normalizer(training, arm):
    views = VIEWS[arm]
    centers, inverses, weights = [], [], []
    for key in views:
        x = np.stack([row[key] for row in training])
        sd = x.std(axis=0)
        live = sd > 1e-5
        centers.append(x.mean(axis=0))
        inverses.append(np.divide(1., sd, out=np.zeros_like(sd), where=live))
        mass = .25 if key == "length" and len(views) > 1 else 1.
        weights.append(np.full(x.shape[1], np.sqrt(mass / max(1, live.sum()))))
    weight = np.concatenate(weights)
    return {
        "center": np.concatenate(centers), "inverse": np.concatenate(inverses),
        "weight": weight / np.linalg.norm(weight),
    }


def normalize(row, model):
    return np.clip((row - model["center"]) * model["inverse"], -5., 5.) * model["weight"]


def similarity(products, left_norm, right_norm):
    distance = np.maximum(left_norm + right_norm - 2. * products, 0.)
    return np.exp(-.50 * distance) + .1 * products


def kernel_models(matrix, labels):
    norm = np.einsum("ij,ij->i", matrix, matrix)
    kernel = similarity(matrix @ matrix.T, norm[:, None], norm[None, :])
    counts = np.bincount(labels, minlength=CLASSES)
    targets = np.eye(CLASSES)[labels]
    result = {"support": matrix, "norm": norm}
    for name, (penalty, power) in REGULARIZATION.items():
        sample_weights = counts[labels].astype(float) ** (-power)
        system = kernel.copy()
        system[np.diag_indices(len(labels))] += penalty * sample_weights.mean() / sample_weights
        result[name] = np.linalg.solve(system, targets)
    return result


def pack_forest(forest):
    fields = {key: [] for key in ("left", "right", "threshold", "column", "posterior")}
    roots, start = [], 0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        roots.append(start)
        classes = np.zeros((tree.node_count, CLASSES))
        classes[:, np.asarray(forest.classes_, dtype=int)] = tree.value[:, 0, :]
        classes /= np.maximum(classes.sum(1, keepdims=True), 1e-12)
        fields["posterior"].append(classes)
        fields["column"].append(tree.feature.astype(np.int32))
        fields["threshold"].append(tree.threshold)
        for key, nodes in (("left", tree.children_left), ("right", tree.children_right)):
            fields[key].append(np.where(nodes < 0, -1, start + nodes).astype(np.int32))
        start += tree.node_count
    return {k: np.concatenate(v) for k, v in fields.items()} | {"roots": np.array(roots, np.int32)}


def tree_votes(model, vector):
    values = vector.astype(np.float32, copy=False)
    nodes = model["roots"].copy()
    for _ in range(66):
        split = model["left"][nodes] >= 0
        if not split.any():
            return model["posterior"][nodes].mean(axis=0)
        active = nodes[split]
        branch = values[model["column"][active]] <= model["threshold"][active]
        nodes[split] = np.where(branch, model["left"][active], model["right"][active])
    raise ValueError("Invalid tree depth")


def forest_model(matrix, labels):
    from sklearn.ensemble import ExtraTreesClassifier
    from threadpoolctl import threadpool_limits

    forest = ExtraTreesClassifier(
        n_estimators=192, min_samples_leaf=3, max_features="sqrt", max_depth=64, n_jobs=1,
        class_weight="balanced", random_state=FOREST_SEED, bootstrap=False,
    )
    with threadpool_limits(limits=1):
        forest.fit(matrix, labels)
    model = pack_forest(forest)
    sample = matrix[:min(32, len(matrix))]
    expected = np.zeros((len(sample), CLASSES))
    expected[:, forest.classes_.astype(int)] = forest.predict_proba(sample)
    if not np.allclose(expected, [tree_votes(model, x) for x in sample], atol=1e-10, rtol=0):
        raise ValueError("Numeric tree export changed model outputs")
    return model


def fit(training, labels, arm):
    model = normalizer(training, arm)
    x = np.stack([normalize(combine(row, arm), model) for row in training])
    model.update(kernel_models(x, labels))
    model.update(forest_model(x, labels))
    return model


def forecast(row, arm, model, recipe=None):
    if recipe is not None and recipe not in RECIPES:
        raise ValueError("Unknown classical model")
    vector = normalize(combine(row, arm), model)
    predictions = {}
    if recipe != "forest":
        product = model["support"] @ vector
        k = similarity(product, model["norm"], vector @ vector)
        for name in REGULARIZATION:
            if name in model:
                predictions[name] = k @ model[name]
    if recipe not in REGULARIZATION:
        predictions["forest"] = tree_votes(model, vector)
    if recipe in (None, "blend"):
        predictions["blend"] = .25 * (predictions["kernel"] + predictions["balanced"]) + .5 * predictions["forest"]
    result = {name: (4. * raw).astype(np.float32) for name, raw in predictions.items()}
    if any(not np.isfinite(x).all() or x.shape != (CLASSES,) for x in result.values()):
        raise ValueError("Invalid ranking scores")
    return result if recipe is None else result[recipe]


def freeze_model(model, recipe):
    fields = {"center", "inverse", "weight"}
    if recipe != "forest":
        fields.update(("support", "norm"))
        fields.update(REGULARIZATION if recipe == "blend" else (recipe,))
    if recipe in ("forest", "blend"):
        fields.update(("roots", "left", "right", "column", "threshold", "posterior"))
    return {key: model[key] for key in sorted(fields)}
