from __future__ import annotations

import argparse
import gc
import io
import json
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack

from scripts.maptask_context import CORPUS, OUTPUT, PIN, SPEC
from scripts.maptask_context_cache import CACHE
from scripts.maptask_download import WORK, checksum, read_checked, save
from scripts.maptask_open import FOLDS, partition
from scripts.maptask_open_calibration import labels_and_groups
from scripts.maptask_open_stack import PIN as CHOICE_PIN
from scripts.maptask_open_stack import choose, features, probs, train_pairs
from scripts.maptask_report import DIR

CACHE_SHA = "4443193be3f3ca72dc75f16eab8152f98e55aea6d3ba1aedd9cc0293d6ea6eb7"
SCHEMA = json.loads(read_checked(DIR / "maptask_context_features.json", CACHE_SHA))
METHOD = SPEC["model"]
if SPEC["selection_recipe"] != CHOICE_PIN:
    raise ValueError("The training decision function changed")


def matrix(part, view):
    if part not in {"train", "dev", "exact", "broad"} or view not in {"none", "gaps", "history", "full"}:
        raise ValueError("Unregistered context variant")
    blocks = ["current"] + (["gaps", "history"] if view == "full" else [] if view == "none" else [view])
    pieces = []
    for block in blocks:
        name = "dev" if part != "train" and block == "current" else part
        schema = SCHEMA["blocks"][block]
        index = schema[name]
        n = index["n"]
        buffer = read_checked(CACHE / block / (name + ".bin"), index["sha256"])
        raw = np.frombuffer(buffer, dtype=np.int32)
        ptr = raw[: n + 1]
        indices = raw[n + 1 :]
        if ptr[-1] != index["nonzero"] or len(indices) != ptr[-1] or np.any(np.diff(ptr) < 0):
            raise ValueError("Damaged sparse matrix")
        pieces.append(
            csr_matrix((np.ones(len(indices), np.float32), indices, ptr), shape=(n, schema["width"]))
        )
    return hstack(pieces, format="csr", dtype=np.float32) if len(pieces) > 1 else pieces[0]


def transform(dense, center, scale):
    z = np.clip((dense - center) / scale, -6, 6)
    return np.column_stack((np.ones(len(z)), z))


def linear(weights, x, sparse):
    pivot = x.shape[1]
    return x @ weights[:pivot] + sparse @ weights[pivot:]


def objective(parameters, x, sparse, y, weight, precondition, outputs):
    w = parameters.reshape(-1, outputs) / precondition
    probs_all = probs(linear(w, x, sparse))
    idx = np.arange(len(y)), y
    ridge = METHOD["ridge"]
    loss = -weight @ np.log(probs_all[idx]) + 0.5 * ridge * np.sum(w[1:] ** 2)
    probs_all[idx] -= 1
    diff = np.ascontiguousarray(probs_all[:, :outputs] * weight[:, None])
    grad = np.vstack((x.T @ diff, sparse.T @ diff))
    grad[1:] += ridge * w[1:]
    return float(loss), (grad / precondition).ravel()


def fit(x, sparse, y, outputs):
    counts = np.bincount(y)
    if len(counts) != outputs + 1 or not min(counts):
        raise ValueError("Every eligible class must be present")
    weight = np.ones(len(y)) if outputs == 2 else len(y) / (2 * counts[y])
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-7] = 1
    dense = transform(x, center, scale)
    curvature = np.r_[np.einsum("ij,ij->j", dense, dense), sparse.sum(axis=0).A1]
    precondition = np.sqrt(0.25 * curvature + METHOD["ridge"])[:, None]
    opts = {k: METHOD[k] for k in ("maxiter", "ftol", "maxcor")}
    result = minimize(
        objective,
        np.zeros(len(precondition) * outputs),
        args=(dense, sparse, y, weight, precondition, outputs),
        method="L-BFGS-B",
        jac=True,
        options=opts,
    )
    if not result.success and result.nit != opts["maxiter"]:
        raise ValueError(f"Optimization failed: {result.message}")
    coef = result.x.reshape(-1, outputs) / precondition
    if not np.isfinite(coef).all() or not np.isfinite(result.fun):
        raise ValueError("Nonfinite fit")
    return (center, scale, coef), {
        "iterations": int(result.nit),
        "success": bool(result.success),
        "max_abs_gradient": float(np.max(np.abs(result.jac))),
        "objective": float(result.fun),
        "n": len(y),
    }


def predict(state, raw, sparse):
    center, scale, weights = state
    values = linear(weights, transform(raw, center, scale), sparse)
    if not np.isfinite(values).all():
        raise ValueError("Invalid logits")
    return values


def inputs(source):
    train, _ = partition("train")
    dev, _ = partition("dev")
    ids = [r.id for r in dev]
    tags, instruction, folds = labels_and_groups(train)
    y = np.where(tags == -1, 2, tags)
    paired = train_pairs(train)
    if not np.array_equal(folds[paired[0]], folds[paired[1]]):
        raise ValueError("Held-out groups overlap")
    replies = []
    blob = read_checked(WORK / "train" / "labels.jsonl", CORPUS["parts"]["train"]["sha256"]["labels"])
    for row, line in zip(train, blob.splitlines(), strict=True):
        label = json.loads(line)
        if label["id"] != row.id:
            raise ValueError("Broken reply order")
        value = label["next_reply"]
        replies.append(-1 if value is None else 1 - value)
    current = "text_duration_role" if source == "text" else source
    x, z = features(current, train, dev, folds)
    return ids, x, z, folds, y, instruction, paired, np.asarray(replies)


def calibration(x, sparse, folds, y, paired, instruction):
    oof = np.full((len(y), 3), np.nan)
    fits = {}
    for fold in FOLDS:
        held = folds == fold
        model, stats = fit(x[~held], sparse[~held], y[~held], 2)
        oof[held] = probs(predict(model, x[held], sparse[held]))
        fits[str(fold)] = stats
    if not np.isfinite(oof).all():
        raise ValueError("Missing held group predictions")
    rules = {str(b): choose(oof, None, y, paired, instruction, b, False) for b in METHOD["budgets"]}
    return fits, rules


def run(source, view):
    if source not in SPEC["models"] or view not in SPEC["models"][source]:
        raise ValueError("Requested arm was not preregistered")
    start = perf_counter()
    ids, x, z, folds, y, instruction, paired, replies = inputs(source)
    gc.collect()
    sparse = matrix("train", view)
    if len(x) != sparse.shape[0]:
        raise ValueError("Sparse and dense rows disagree")
    ready = perf_counter()
    fit_stats, rules = calibration(x, sparse, folds, y, paired, instruction)
    target, fit_stats["target"] = fit(x, sparse, y, 2)
    eligible = replies >= 0
    reply, fit_stats["next_reply"] = fit(x[eligible], sparse[eligible], replies[eligible], 1)
    fitted = perf_counter()
    prefix = OUTPUT / "scores" / source / view
    del sparse, x
    gc.collect()
    sink = io.BytesIO()
    np.savez(
        sink,
        target_center=target[0],
        target_scale=target[1],
        target_weights=target[2],
        reply_center=reply[0],
        reply_scale=reply[1],
        reply_weights=reply[2],
    )
    save(prefix.with_suffix(".npz"), sink.getvalue())
    out = {
        "source": source,
        "view": view,
        "protocol": PIN,
        "features": CACHE_SHA,
        "base": SPEC["frozen_open_scores"],
        "model": checksum(prefix.with_suffix(".npz")),
        "rules": rules,
        "fits": fit_stats,
        "ids": ids,
        "scores": {},
    }
    for variant in ("dev",) if view == "none" else ("dev", "exact", "broad"):
        held = matrix(variant, view)
        out["scores"][variant] = {
            "target": predict(target, z, held).tolist(),
            "next_reply": predict(reply, z, held)[:, 0].tolist(),
        }
        del held
    path = prefix.with_suffix(".json")
    save(path, json.dumps(out, sort_keys=True, allow_nan=False).encode())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    return {
        "source": source,
        "view": view,
        "sha256": checksum(path),
        "peak_mib": round(peak, 2),
        "elapsed": round(perf_counter() - start, 4),
        "prep_s": round(ready - start, 4),
        "fit_s": round(fitted - ready, 4),
        "iterations": [s["iterations"] for s in fit_stats.values()],
        "capped": [k for k, s in fit_stats.items() if not s["success"]],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=tuple(SPEC["models"]))
    p.add_argument("view", choices=("none", "gaps", "history", "full"))
    opt = p.parse_args()
    print(json.dumps(run(opt.source, opt.view), sort_keys=True))
