import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit as odds

from scripts.mapaction_calibrate import SETTINGS, actions, choose, read
from scripts.mapaction_data import FOLDS, LOCK, divide, identities, rows, separate
from scripts.mapaction_model import supervision
from scripts.maptask_download import checksum, read_checked
from scripts.v6_turn_text import BASE, DESIGN, SPEC, VIEWS, embeddings

FIT = SPEC["fit"]


def logit(x, y, penalty, *, positive):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if (set(y) != {0, 1} or x.ndim != 2 or x.shape[0] != len(y)
            or not np.isfinite(x).all() or penalty <= 0):
        raise ValueError("Non-degenerate aligned inputs required")
    start = np.r_[np.zeros(x.shape[1]), odds(y.mean())]

    def objective(beta):
        w = beta[:-1]
        raw = x @ w + beta[-1]
        delta = expit(raw) - y
        value = np.logaddexp(0, raw).sum() - raw @ y + .5 * penalty * (w @ w)
        return value, np.r_[x.T @ delta + penalty * w, delta.sum()]

    settings = {"gtol": FIT["stop_norm"], "maxiter": FIT["max_iterations"]}
    if positive:
        bounds = [(0, None)] * x.shape[1] + [(None, None)]
        result = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds,
                          options={**settings, "ftol": 1e-13})
    else:
        def hessian(beta):
            p = expit(predict(x, beta))
            scale = p * (1 - p)
            h = np.eye(len(beta)) * penalty
            h[:-1, :-1] += (x.T * scale) @ x
            h[:-1, -1] = h[-1, :-1] = x.T @ scale
            h[-1, -1] = scale.sum()
            return h

        result = minimize(objective, start, method="trust-exact", jac=True, hess=hessian, options=settings)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(result.message)
    return result.x


def tasks(labels):
    current, _, reply = labels.T
    scope = current != 2
    return ((np.ones_like(scope), scope), (scope, current), (reply >= 0, reply))


def train(x, labels):
    return np.column_stack([logit(x[m], y[m], FIT["l2"], positive=False) for m, y in tasks(labels)])


def predict(x, model):
    return x @ model[:-1] + model[-1]


def crossfit(x, labels, splits):
    result = np.full((len(labels), 3), np.nan)
    for fit, held in splits:
        if (len(set(held)) != len(held) or np.isfinite(result[held]).any() or np.intersect1d(fit, held).size):
            raise ValueError("Repeated or overlapping test observations")
        result[held] = predict(x[held], train(x[fit], labels[fit]))
    if not np.isfinite(result).all():
        raise ValueError("Missing training predictions")
    return result


def combine(branches, weights):
    return np.einsum("nbt,bt->nt", np.stack(branches, axis=1), weights[:-1]) + weights[-1]


def pool_oof(branches, labels, predictions):
    inputs = np.stack(branches, axis=1)
    weights = np.column_stack([
        logit(inputs[m, :, j], y[m], FIT["calibration_l2"], positive=True)
        for j, (m, y) in enumerate(tasks(labels))
    ])
    return weights, combine(predictions, weights)


def prob(logits):
    scope, conditional = logits[:, :2].T
    p, c = expit(scope), expit(conditional)
    return np.column_stack((p * (1 - c), p * c, 1 - p))


def rule(oof, labels, pairs):
    return choose(prob(oof), labels, pairs, FIT["training_precision"], SETTINGS["costs"])


def validate_donors(dev, order):
    if sorted(order) != list(range(len(dev))):
        raise ValueError("Each development row must appear once")
    for i, index in enumerate(order):
        row, donor = dev[i], dev[index]
        if i != index and (row["text"] != donor["text"] or row["role"] != donor["role"]
                           or row["dialogue"] == donor["dialogue"]):
            raise ValueError("Matched history must preserve the words and the role in a distinct dialogue")
    return sum(i != j for i, j in enumerate(order))


def branches_for(config, semantic, acoustic, order, variant):
    source, views = config
    margins = [acoustic[source][variant]] if source else []
    for name in views:
        branch = semantic[name]
        if variant == "history_exact" and name == "prior_and_current":
            if sorted(order) != list(range(len(branch))):
                raise ValueError("Expected a permutation of development rows")
            branch = branch[order]
        margins.append(branch)
    return margins


def text_branches(training, dev, labels):
    from scripts.mapaction_data import HOLDOUTS

    if SPEC["folds"] != {str(k): v for k, v in HOLDOUTS.items()}:
        raise ValueError("Changed training folds")
    keys = identities(training)
    splits = [divide(training, g, keys) for g in FOLDS if g]
    train_ids, x = embeddings("train")
    dev_ids, test = embeddings("dev")
    if train_ids != [r["id"] for r in training] or dev_ids != [r["id"] for r in dev]:
        raise ValueError("Misaligned turns")
    weights, oof, margins = {}, {}, {}
    for j, name in enumerate(VIEWS):
        view = x[:, j].astype(np.float64)
        oof[name] = crossfit(view, labels, splits)
        weights[name] = train(view, labels)
        margins[name] = predict(test[:, j], weights[name])
    return weights, oof, margins


def acoustic_branches(dev_ids, labels, pairs):
    from scripts.mapaction_data import OUT

    pins = json.loads(read_checked(LOCK, SPEC["acoustic_lock"]))
    scores = {}
    for name in sorted({arm for arm, _ in SPEC["models"].values() if arm}):
        saved = json.loads(read_checked(OUT / "predictions" / f"{name}.json", pins["scores"][name]))
        names, dev, raw, y, matched, _, files = read(name)
        if (names != dev_ids or names != saved["ids"] or not np.array_equal(y, labels)
                or not np.array_equal(matched, pairs) or saved["files"] != {str(k): v for k, v in files.items()}):
            raise ValueError("Acoustic metadata or model outputs changed")
        scores[name] = {"oof": raw.mean(axis=0), **{k: v.mean(axis=0) for k, v in dev.items()}}
    return scores


def encode_actions(margins, policy):
    if margins.ndim != 2 or margins.shape[1] != 3 or not np.isfinite(margins).all():
        raise ValueError("Invalid turn margins")
    return np.column_stack((margins, actions(prob(margins), policy)))


def fit_policy():
    from scripts.mapaction_design import donors

    training = rows("train")
    dev = rows("dev")
    separate(training, dev)
    ids = [r["id"] for r in dev]
    labels, pairs = supervision(training)
    order = donors()["exact"]
    changed = validate_donors(dev, order)
    acoustic = acoustic_branches(ids, labels, pairs)
    weights, oof, semantic = text_branches(training, dev, labels)
    if not np.array_equal(semantic["current"][order], semantic["current"]):
        raise ValueError("Same-word role control changed the text expert")
    arrays = {f"weights_{k}": w for k, w in weights.items()}
    policies = {}
    for name, config in SPEC["models"].items():
        training_scores = branches_for(config, oof, acoustic, order, "oof")
        standard = branches_for(config, semantic, acoustic, order, "dev")
        parameters, test_margins = pool_oof(training_scores, labels, standard)
        train_margins = combine(training_scores, parameters)
        policy = rule(train_margins, labels, pairs)
        arrays[f"pool_{name}"] = parameters
        policies[name] = policy
        arrays[name] = encode_actions(test_margins, policy)
        if name == SPEC["primary"]:
            for replacement, variant in [("permute_speech_exact", "exact"), ("permute_prior", "history_exact")]:
                altered = branches_for(config, semantic, acoustic, order, variant)
                arrays[replacement] = encode_actions(combine(altered, parameters), policy)
        print(name, round(float(policy["oof_precision"]), 4), round(float(policy["oof_recall"]), 4), flush=True)
    return arrays, {"ids": ids, "policies": policies, "changed_history_indices": changed}


def stamp():
    return {
        "code": checksum(Path(__file__)),
        "design": checksum(DESIGN),
        "lock": checksum(LOCK),
        **{k: checksum(BASE / f"{k}.npz") for k in ("train", "dev")},
    }


def export():
    from scripts.v6_cache import save

    pins = stamp()
    data, card = fit_policy()
    if pins != stamp():
        raise ValueError("Training inputs changed")
    path = BASE / "decisions.npz"
    payload = json.dumps(card, sort_keys=True, allow_nan=False, default=float).encode()
    save(path, pins, {**data, "card": np.frombuffer(payload, dtype=np.uint8)})
    print(checksum(path), flush=True)


if __name__ == "__main__":
    export()
