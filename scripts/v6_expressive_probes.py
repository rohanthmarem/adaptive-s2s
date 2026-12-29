import hashlib

import numpy as np


ACTORS = ("ex01", "ex02", "ex03", "ex04")
SEED = 291229
BLOCK = 128


def targets(groups, classes):
    rng = np.random.default_rng(SEED)
    labels = np.eye(classes)
    result = np.empty((groups, classes, 2 * classes), np.float64)
    result[:, :, :classes] = labels
    for group in result:
        group[:, classes:] = labels[rng.permutation(classes)]
    return result


def ridge(features, train, y, held):
    if (
        features.ndim != 2 or not features.shape[1] or features.dtype.kind != "f"
        or train.ndim != 1 or held.ndim != 1 or not len(train)
        or train.dtype.kind not in "iu" or held.dtype.kind not in "iu"
        or y.ndim != 2 or len(y) != len(train) or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite targets and aligned training rows")
    ids = np.concatenate((train, held))
    if ids.min() < 0 or ids.max() >= len(features) or len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate, overlapping or out-of-bounds split")
    n, d = len(train), features.shape[1]
    x = np.empty((n, d), np.float64)
    for start in range(0, n, BLOCK):
        part = slice(start, start + BLOCK)
        x[part] = features[train[part]]
    if not np.isfinite(x).all():
        raise ValueError("Invalid training feature")
    mean = x.mean(0)
    x -= mean
    scale = np.maximum(np.sqrt(np.einsum("ij,ij->j", x, x) / n), 1e-5)
    x /= scale
    center = x.mean(0)
    x -= center
    intercept = y.mean(0, dtype=np.float64)
    centered = y - intercept
    if d <= n:
        gram = x.T @ x
        rhs = x.T @ centered
        del x
    else:
        gram = x @ x.T
        rhs = centered
    gram.flat[::len(gram) + 1] += 1.0
    weights = np.linalg.solve(gram, rhs)
    del gram
    if n < d:
        weights = x.T @ weights
        del x
    result = np.empty((len(held), y.shape[1]), np.float64)
    for start in range(0, len(held), BLOCK):
        part = slice(start, start + BLOCK)
        test = features[held[part]].astype(np.float64, copy=True)
        test -= mean
        test /= scale
        test -= center
        result[part] = test @ weights + intercept
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite ridge prediction")
    return result


def split(actors, families, speaker):
    held = np.flatnonzero(actors == speaker)
    forbidden = {families[i] for i in held}
    train = np.array([
        i for i in range(len(actors))
        if actors[i] != speaker and families[i] not in forbidden
    ], dtype=np.int64)
    return train, held


def predict(actors, families, rows, arrays):
    classes = rows.shape[1]
    views = {
        "small": arrays["small"],
        "pair24": arrays["pair24"],
        "duration_only": arrays["samples"][:, None].astype(np.float64) / 16000,
    }
    valid = {name: np.isfinite(x).all(1) for name, x in views.items()}
    names = (*views, "small_shuffled", "pair24_shuffled")
    answers = {name: np.full(rows.shape, -1, dtype=np.int8) for name in names}
    answers["constant"] = np.zeros(rows.shape, dtype=np.int8)
    folds = {}
    for speaker in ACTORS:
        train, held = split(actors, families, speaker)
        counts = len(set(actors[train]))
        y = targets(len(train), classes)
        fold = {
            "held_groups": len(held),
            "train_groups": len(train),
            "purged": len(rows) - len(train) - len(held),
            "train_actors": counts,
            "eligible": bool(len(held) and counts == 3),
            "shuffle_sha256": hashlib.sha256(y[:, :, classes:].argmax(-1).astype(np.uint8).tobytes()).hexdigest(),
            "views": {},
        }
        folds[speaker] = fold
        test_ids = rows[held].ravel()
        for name, x in views.items():
            complete = valid[name][rows[train]].all(1)
            fit = train[complete]
            train_actors = len(set(actors[fit]))
            use = valid[name][test_ids]
            eligible = fold["eligible"] and train_actors == 3
            fold["views"][name] = {
                "train_groups": len(fit),
                "dropped_train_groups": len(train) - len(fit),
                "train_actors": train_actors,
                "held_invalid": int((~use).sum()),
                "eligible": eligible,
            }
            if not eligible or not use.any():
                continue
            joint = ridge(x, rows[fit].ravel(), y[complete].reshape(-1, classes * 2), test_ids[use])
            for key, values in ((name, joint[:, :classes]), (name + "_shuffled", joint[:, classes:])):
                if key in answers:
                    output = np.full(len(test_ids), -1, dtype=np.int8)
                    output[use] = values.argmax(1)
                    answers[key][held] = output.reshape(-1, classes)
    return folds, answers
