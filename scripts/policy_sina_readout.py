from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from scripts import policy_sina_metrics as metrics


LISTENERS = ("small", "wide", "gated", "late")
METHODS = ("text", "duration", "prosody", *LISTENERS, *(name + "_first" for name in LISTENERS))
ARMS = (*METHODS, "chance", "gated_shuffled")
GRID = (1e-7, 1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0)


def validate(data, manifest):
    n = len(manifest)
    spec = {
        "id": (np.uint8, (n, 32)), "samples": (np.int64, (n,)), "ticks": (np.int64, (n,)),
        "prosody": (np.float32, (n, 20)),
        **{arm: (np.float32, (n, 5, 192)) for arm in LISTENERS},
        **{arm + "_logits": (np.float32, (n, 3, 8)) for arm in LISTENERS},
    }
    if not n or data.keys() != spec.keys():
        raise ValueError("P75 capsule field mismatch")
    for name, (dtype, shape) in spec.items():
        x = data[name]
        if (
            not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.dtype != dtype or x.shape != shape or not np.isfinite(x).all()
        ):
            raise ValueError("P75 capsule shape, dtype or validity mismatch")
    expected = b"".join(bytes.fromhex(uid) for uid, _ in manifest)
    counts = np.array([samples for _, samples in manifest], np.int64)
    if (
        data["id"].tobytes() != expected or not np.array_equal(data["samples"], counts)
        or not np.array_equal(data["ticks"], (counts + 1279) // 1280)
        or not np.array_equal(data["prosody"][:, 0], (data["ticks"] * 4 / 50).astype(np.float32))
        or not (data["small"] == data["small"][:, :1]).all()
    ):
        raise ValueError("P75 identity, sample count, tick or repeated view mismatch")


def matrix(name, data, rows):
    if name == "text":
        scripts = np.array([row["sentence"] for row in rows])
        if scripts.dtype.kind not in "iu" or np.any((scripts < 1) | (scripts > 6)):
            raise ValueError("Invalid sentence ID")
        return np.eye(6)[scripts - 1]
    if name == "duration":
        return np.log(data["samples"][:, None] / 16000)
    if name == "prosody":
        return data["prosody"]
    if name in LISTENERS:
        return np.concatenate([data[key].reshape(len(rows), -1) for key in (name, name + "_logits")], axis=1)
    if name in METHODS and name.endswith("_first"):
        return data[name.removesuffix("_first")][:, 0]
    raise ValueError("Unregistered P75 input")


@dataclass(frozen=True, slots=True, eq=False)
class Split:
    fit: np.ndarray
    held: np.ndarray
    inner: tuple


def split(rows, name):
    if name == "csif":
        groups = ("train", "validation", "test")
        family = name
    elif name in ("sicv1", "sicv2", "sicv3"):
        family = "sicv"
        held = int(name[-1])
        groups = (*[x for x in (1, 2, 3) if x != held], held)
    else:
        raise ValueError("Unknown P75 split")
    speakers = defaultdict(set)
    for row in rows:
        speakers[row["speaker"]].add(row[family])
    if any(len(parts) != 1 for parts in speakers.values()) or {r[family] for r in rows} != set(groups):
        raise ValueError("Missing or overlapping P75 folds")
    labels = np.array([row[family] for row in rows])
    fit = np.flatnonzero(labels != groups[2])
    test = np.flatnonzero(labels == groups[2])
    a, b = (np.flatnonzero(labels[fit] == group) for group in groups[:2])
    return Split(fit, test, ((a, b),) if family == "csif" else ((a, b), (b, a)))


def balanced(target):
    positive = np.flatnonzero(target > 0)
    negative = np.flatnonzero(target <= 0)
    if not len(positive) or not len(negative):
        raise ValueError("Cannot balance a single class")
    minority = positive if len(positive) < len(negative) else negative
    return np.concatenate([np.arange(len(target)), np.resize(minority, abs(len(positive) - len(negative)))])


def kernels(train, evaluation):
    center = train.mean(axis=0, dtype=np.float64)
    sd = train.std(axis=0, dtype=np.float64)
    constant = train.max(axis=0) == train.min(axis=0)
    sd[constant] = 1
    center[constant] = train[0, constant]
    x = (train - center) / sd
    y = (evaluation - center) / sd
    return x @ x.T, y @ x.T


def predict(train, target, evaluation, regression_c, classification_c):
    from sklearn.svm import SVC, SVR

    k, test = kernels(train, evaluation)
    order = balanced(target)
    kk = k[np.ix_(order, order)]
    xt = test[:, order]
    for cr, cc in zip(regression_c, classification_c, strict=True):
        reg = SVR(C=cr, kernel="precomputed", epsilon=0.1).fit(k, target)
        cls = SVC(C=cc, kernel="precomputed").fit(kk, target[order] > 0)
        if reg.fit_status_ or cls.fit_status_:
            raise ValueError("P75 solver did not converge")
        scores = metrics.vector(reg.predict(test), len(evaluation))
        decisions = cls.predict(xt)
        yield scores, decisions


def calibrate(fit, target, held, inner):
    truth = metrics.vector(target, len(fit))
    dev_y = np.concatenate([truth[j] for _, j in inner])
    continuous = [[] for _ in GRID]
    categorical = [[] for _ in GRID]
    for i, j in inner:
        if len(i) + len(j) != len(fit) or not np.array_equal(np.sort(np.r_[i, j]), np.arange(len(fit))):
            raise ValueError("Invalid inner P75 partition")
        for k, (score, decision) in enumerate(predict(fit[i], truth[i], fit[j], GRID, GRID)):
            continuous[k].append(score)
            categorical[k].append(decision)
    rmse = [np.sqrt(np.mean((np.concatenate(s) - dev_y) ** 2)) for s in continuous]
    uar = [metrics.uar(dev_y, np.concatenate(d)) for d in categorical]
    if None in uar or not np.isfinite(rmse).all():
        raise ValueError("Missing P75 development metric")
    cr = GRID[int(np.argmin(rmse))]
    cc = GRID[int(np.argmax(uar))]
    scores, decisions = next(predict(fit, truth, held, [cr], [cc]))
    return scores, decisions, {"regression": cr, "classification": cc}


def shift(rows):
    cells = defaultdict(list)
    for i, record in enumerate(rows):
        cells[record["speaker"], record["sentence"]].append(i)
    result = np.arange(len(rows))
    for ids in cells.values():
        result[ids] = np.roll(ids, 1)
    return result


def forecast(data, rows, indices, target):
    y = metrics.vector(target, len(indices.fit))
    held = [rows[i] for i in indices.held]
    estimates = {}
    decisions = {}
    selected = {}
    for method in METHODS:
        x = matrix(method, data, rows)
        evaluation = x[indices.held]
        scores, classes, selected[method] = calibrate(
            x[indices.fit], y, np.eye(6) if method == "text" else evaluation, indices.inner,
        )
        if method == "text":
            script = evaluation.argmax(axis=1)
            scores, classes = scores[script], classes[script]
        estimates[method], decisions[method] = scores, classes
    estimates["chance"] = np.zeros(len(held))
    decisions["chance"] = np.full(len(held), 2 * np.count_nonzero(y > 0) > len(y), dtype=bool)
    order = shift(held)
    estimates["gated_shuffled"] = estimates["gated"][order]
    decisions["gated_shuffled"] = decisions["gated"][order]
    return estimates, decisions, selected
