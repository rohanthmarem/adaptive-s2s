import hashlib
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

from policy_iud import stamp

EPS = 1e-9


@dataclass(frozen=True)
class Pairs:
    positive: np.ndarray
    negative: np.ndarray
    speaker: np.ndarray
    family: np.ndarray

    def __len__(self):
        return len(self.speaker)

    def take(self, mask):
        return Pairs(self.positive[mask], self.negative[mask], self.speaker[mask], self.family[mask])

    def usable(self, valid):
        return self.take(valid[self.positive] & valid[self.negative])

    def indices(self):
        return np.r_[self.positive, self.negative]


def pairs(indices, labels):
    lookup = {key: i for i, key in enumerate(indices)}
    groups = defaultdict(dict)
    for key, row in labels.items():
        joined = groups[row["speaker"], row["family"], row["word_id"]]
        answer = row["correct"]
        if answer not in (0, 1) or answer in joined:
            raise ValueError("Duplicate actor reading")
        joined[answer] = lookup[key]
    if len(lookup) != len(indices) or any(set(group) != {0, 1} for group in groups.values()):
        raise ValueError("Incomplete or duplicated sample")
    order = sorted(groups)
    return Pairs(
        np.array([groups[k][0] for k in order]), np.array([groups[k][1] for k in order]),
        np.array([k[0] for k in order]), np.array([k[1] for k in order]),
    )


def partition(keys, seed):
    order = sorted(set(keys), key=lambda key: stamp([seed, str(key)]))
    assigned = {key: i % 3 for i, key in enumerate(order)}
    return np.asarray([assigned[x] for x in keys])


def folds(table, seed):
    people = partition(table.speaker, seed)
    families = partition(table.family, seed)
    for i, j in product(range(3), repeat=2):
        test = (people == i) & (families == j)
        train = (people != i) & (families != j)
        if not test.any() or not train.any():
            raise ValueError("Need at least three crossed speaker and family folds")
        yield table.take(train), table.take(test)


def swapped(table, seed):
    exchange = np.random.default_rng(seed).permutation(len(table)) < len(table) // 2
    return Pairs(
        np.where(exchange, table.negative, table.positive),
        np.where(exchange, table.positive, table.negative),
        table.speaker, table.family,
    )


def events(first, second, usable_a, usable_b):
    valid = usable_a & usable_b
    correct_a = (first >= -EPS) & usable_a
    correct_b = (second < -EPS) & usable_b
    order = np.where(abs(first - second) <= EPS, 0.5, (first > second).astype(float))
    return {
        "both": (correct_a & correct_b).astype(float),
        "order": order * valid,
        "correct": correct_a.astype(float) + correct_b,
        "coverage": valid.astype(float),
        "tie": (valid & (order == .5)).astype(float),
    }


def utility(table, valid, predictions):
    first, second = table.positive, table.negative
    events_per_pair = events(predictions[first], predictions[second], valid[first, None], valid[second, None])
    values = .5 * (events_per_pair["both"] + events_per_pair["order"])
    return np.stack([values[table.family == f].mean(0) for f in np.unique(table.family)]).mean(0)


def scale(x):
    return np.maximum(np.sqrt(np.mean(np.square(x, dtype=float), axis=0)), 1e-5)


def normalized(x, rms):
    return np.clip(x / rms, -6., 6.)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def prepare(grams, training, validation):
    base = training.indices()
    held = validation.indices()
    matrices = {}
    registered = {}
    for name, x in grams.items():
        rms = scale(x[base])
        registered[name] = digest(rms)
        design = normalized(x[base], rms)
        target = normalized(x[held], rms)
        matrices[name] = (design @ design.T / design.shape[1], target @ design.T / design.shape[1])
    return matrices, registered


def kernel(grams, blocks):
    k, h = zip(*(grams[name] for name in blocks), strict=True)
    return np.mean(k, axis=0), np.mean(h, axis=0)


def objective(gram, cross, name):
    half = len(gram) // 2
    if name == "single":
        return gram, cross, np.r_[np.ones(half), -np.ones(half)]
    if name != "paired":
        raise ValueError("Unknown objective")
    contrast = .5 * (gram[:half] - gram[half:])
    changes = .5 * (contrast[:, :half] - contrast[:, half:])
    return changes, .5 * (cross[:, :half] - cross[:, half:]), np.ones(half)


def solve(gram, y, penalty):
    return np.linalg.solve(gram + penalty * np.eye(len(y)), y)


def evaluate(grams, blocks, methods):
    gram, cross = kernel(grams, blocks)
    scores = []
    for name, penalty in methods:
        k, h, y = objective(gram, cross, name)
        scores.append(h @ solve(k, y, penalty))
    return np.column_stack(scores)


def tune(dataset, table, valid, arms, spec):
    methods = list(product(spec["objectives"], spec["lambda"]))
    oof = {name: np.full((len(valid), len(methods)), np.nan) for name in arms}
    certificates = []
    for candidate, held in folds(table, spec["seed"]):
        training = candidate.usable(valid)
        if not len(training):
            raise ValueError("All eligible training pairs unavailable")
        indices = held.indices()
        if any(np.isfinite(x[indices]).any() for x in oof.values()):
            raise ValueError("Duplicate validation prediction")
        grams, scales = prepare(dataset, training, held)
        for name, blocks in arms.items():
            oof[name][indices] = evaluate(grams, blocks, methods)
        certificates.append({
            "train": training.indices().tolist(), "held": indices.tolist(),
            "scales": scales, "train_pairs": len(training), "held_pairs": len(held),
        })
    result = {}
    for name, matrix in oof.items():
        if not np.isfinite(matrix).all():
            raise ValueError("Incomplete crossed validation")
        u = utility(table, valid, matrix)
        chosen = int(u.argmax())
        objective_name, penalty = methods[chosen]
        result[name] = {
            "objective": objective_name, "lambda": penalty, "utility": float(u[chosen]),
            "grid": u.tolist(), "oof_scores": digest(matrix),
        }
    return result, oof, certificates


def fit(dataset, table, arms, chosen, seed, contender):
    indices = table.indices()
    scales = {key: scale(x[indices]) for key, x in dataset.items()}
    blocks = {key: normalized(x[indices], scales[key]) for key, x in dataset.items()}
    kernels = {key: x @ x.T / x.shape[1] for key, x in blocks.items()}
    locations = {int(k): i for i, k in enumerate(indices)}
    model = {"scale__" + k: value for k, value in scales.items()}
    models = dict(arms)
    if contender:
        models["shuffle_train"] = models[contender]
    for name, selected in models.items():
        null = name == "shuffle_train"
        config = chosen[contender if null else name]
        positions = [locations[int(i)] for i in swapped(table, seed).indices()] if null else np.arange(len(indices))
        summed = np.mean([kernels[key] for key in selected], axis=0)
        sorted_kernel = summed[np.ix_(positions, positions)]
        k, _, y = objective(sorted_kernel, sorted_kernel[:1], config["objective"])
        dual = solve(k, y, config["lambda"])
        if config["objective"] == "paired":
            dual = .5 * np.r_[dual, -dual]
        for key in selected:
            x = blocks[key][positions]
            model[name + "__" + key] = (dual @ x) / (len(selected) * x.shape[1])
    if not all(np.isfinite(x).all() for x in model.values()):
        raise ValueError("Invalid weights or normalizers")
    return model


def predict(dataset, model):
    normalized_blocks = {
        name: normalized(x, model["scale__" + name]) for name, x in dataset.items()
        if "scale__" + name in model
    }
    result = {}
    for key, coefficient in model.items():
        arm, block = key.split("__", 1)
        if arm == "scale":
            continue
        scores = normalized_blocks[block] @ coefficient
        result[arm] = result.get(arm, 0.) + scores
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("Invalid margin")
    return result
