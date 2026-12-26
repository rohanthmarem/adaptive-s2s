from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from scripts.maptask_download import WORK, checksum, read_checked, save
from scripts.maptask_eval import match
from scripts.maptask_probe import (
    DIMENSIONS,
    design,
    load_features,
    margins,
    objective,
    records,
    standardize,
)
from scripts.maptask_report import DIR, PROTOCOL_SHA

SPEC_SHA = "d92fe73104905699e944937fae3a60a8dfe98ea3f98280cbc3eb04dbe79d0c52"
SPEC = json.loads(read_checked(DIR / "maptask_open_protocol.json", SPEC_SHA))
if SPEC["frozen_binary_protocol"] != PROTOCOL_SHA:
    raise ValueError("Binary protocol changed")
CORPUS = json.loads(read_checked(DIR / "maptask_corpus.json", SPEC["corpus_sha256"]))
FOLDS = tuple(SPEC["cross_fit"]["held_out_train_quads"])
INPUTS = tuple(SPEC["inputs"])
HEADS = tuple(SPEC["heads"])
OPEN = WORK / "open"


def jobs():
    for source in INPUTS:
        for fold in FOLDS:
            for head in HEADS:
                if head not in ("request", "acknowledge") or source == "alpha157":
                    yield source, fold, head


def file_prefix(source, fold, head):
    if (source, fold, head) not in jobs():
        raise ValueError("Head outside registered roster")
    return OPEN / source / str(fold) / head


def partition(part):
    if part not in ("train", "dev"):
        raise ValueError("Only train and development data permitted")
    path = WORK / part / "integrity.json"
    if checksum(path) != CORPUS["parts"][part]["integrity"]:
        raise ValueError("Unpinned partition")
    return records(part, "target")


def group_indices(rows, fold):
    if fold not in FOLDS:
        raise ValueError("Unknown held-out group")
    source = WORK / "train" / "metadata.jsonl"
    ids = []
    held = []
    speakers = {}
    examples = []
    with source.open("rb") as f:
        for i, (row, raw) in enumerate(zip(rows, f, strict=True)):
            meta = json.loads(raw)
            q = int(meta["group"][1])
            if q not in FOLDS or meta["id"] != row.id or speakers.setdefault(meta["speaker"], q) != q:
                raise ValueError("Invalid group assignment")
            if q == fold:
                held.append(i)
            else:
                ids.append(i)
                if row.label is not None:
                    examples.append(
                        {
                            "id": row.id,
                            "text": row.text,
                            "frames": row.frames,
                            "speaker": meta["speaker"],
                            "role": row.role,
                            "target": row.label,
                        }
                    )
    if not ids or not held:
        raise ValueError("Empty fold")
    paired = {k for pair in match(examples) for k in pair}
    return np.asarray(ids), np.asarray(held), paired


def outcomes(rows, train, paired, head):
    if head not in HEADS:
        raise ValueError("Unknown objective")
    idx = train
    if head in ("choice", "paired"):
        idx = np.array([i for i in train if rows[i].label is not None])
    if head == "scope":
        labels = np.array([rows[i].label is not None for i in idx], dtype=np.int64)
    else:
        event = int(head != "acknowledge")
        labels = np.array([rows[i].label == event for i in idx], dtype=np.int64)
    counts = np.bincount(labels, minlength=2)
    if not min(counts):
        raise ValueError("Missing training class")
    weights = len(labels) / (2 * counts[labels])
    if head == "paired":
        member = np.array([rows[i].id in paired for i in idx], dtype=np.float64)
        if not member.sum():
            raise ValueError("No training pairs")
        cfg = SPEC["paired_weights"]
        weights = (
            cfg["balanced_empirical"] * weights
            + cfg["uniform_matched_training_members"] * len(labels) * member / member.sum()
        )
    return idx, labels, weights


def solve(sparse, dense, labels, weights):
    cfg = SPEC["fit"]
    width = sparse.shape[1] + 1 + (0 if dense is None else dense.shape[1])
    opts = {"maxiter": cfg["max_iterations"], "ftol": cfg["ftol"], "maxcor": cfg["maxcor"]}
    result = minimize(
        objective,
        np.zeros(width),
        args=(sparse, dense, labels, weights),
        method="L-BFGS-B",
        jac=True,
        options=opts,
    )
    if not all(np.isfinite(x).all() for x in (result.x, result.fun, result.jac)):
        raise ValueError("Nonfinite optimization")
    if not result.success and result.nit != opts["maxiter"]:
        raise ValueError(f"Optimization failed: {result.message}")
    return result.x, {
        "iterations": int(result.nit),
        "success": bool(result.success),
        "max_abs_gradient": float(np.abs(result.jac).max()),
        "objective": float(result.fun),
    }


def checkpoint(coef, vocabulary, params):
    data = io.BytesIO()
    as_text = np.frombuffer(json.dumps(vocabulary, sort_keys=True).encode(), dtype=np.uint8)
    center, scale = (np.empty(0, np.float32), np.empty(0, np.float32)) if params is None else params
    np.savez(data, coef=coef, vocab=as_text, center=center, scale=scale)
    return data.getvalue()


def restore(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as state:
        vocab = json.loads(state["vocab"].tobytes())
        center, scale = state["center"], state["scale"]
        coef = state["coef"]
    if sorted(vocab.values()) != list(range(len(vocab))) or len(coef) != len(vocab) + len(center) + 1:
        raise ValueError("Inconsistent checkpoint width")
    if (
        scale.shape != center.shape
        or np.any(scale <= 0)
        or not all(np.isfinite(v).all() for v in (coef, center, scale))
    ):
        raise ValueError("Invalid checkpoint")
    return coef, vocab, (center, scale) if len(center) else None


def feature_block(part, source, rows, manifest, indices, stats, params=None):
    if source not in DIMENSIONS:
        return None, None
    path = WORK / "embeddings" / part / (source + ".npz")
    matrix, rev = load_features(path, source, rows, manifest, indices)
    digest = checksum(path)
    if stats.setdefault("version", rev) != rev or stats.setdefault(part + "_features", digest) != digest:
        raise ValueError("Inconsistent feature revision")
    return matrix, standardize(matrix, params)


def baseline(source):
    return "text_duration_role" if source in DIMENSIONS else source


def infer(rows, indices, source, matrix, state):
    coef, vocab, _ = state
    selected = [rows[i] for i in indices]
    sparse, _ = design(selected, baseline(source), vocab)
    scores = margins(coef, sparse, matrix)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    return {row.id: float(x) for row, x in zip(selected, scores, strict=True)}


def run(source, fold, head):
    start = perf_counter()
    prefix = file_prefix(source, fold, head)
    train, manifest = partition("train")
    tr, hold, paired = group_indices(train, fold)
    idx, y, weights = outcomes(train, tr, paired, head)
    stats = {
        "n": len(idx),
        "positive": int(y.sum()),
        "matched_members": len(paired),
        "train_manifest": manifest,
    }
    sparse, vocab = design([train[i] for i in idx], baseline(source))
    matrix, params = feature_block("train", source, train, manifest, idx, stats)
    prepared = perf_counter()
    coef, diagnostics = solve(sparse, matrix, y, weights)
    fitted = perf_counter()
    del sparse, matrix
    gc.collect()
    blob = checkpoint(coef, vocab, params)
    save(prefix.with_suffix(".npz"), blob)
    stats.update(checkpoint=hashlib.sha256(blob).hexdigest(), optimization=diagnostics)
    del coef, vocab, params
    state = restore(blob)
    held, _ = feature_block("train", source, train, manifest, hold, stats, state[2])
    oof = infer(train, hold, source, held, state)
    del held, train
    gc.collect()
    dev, dev_manifest = partition("dev")
    ids = np.arange(len(dev))
    held, _ = feature_block("dev", source, dev, dev_manifest, ids, stats, state[2])
    outputs = infer(dev, ids, source, held, state)
    stats["dev_manifest"] = dev_manifest
    result = {
        "protocol": SPEC_SHA,
        "input": source,
        "head": head,
        "held": fold,
        "stats": stats,
        "oof": oof,
        "dev": outputs,
    }
    path = prefix.with_suffix(".json")
    save(path, (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    return {
        "input": source,
        "fold": fold,
        "head": head,
        "sha256": checksum(path),
        "peak_mib": round(peak, 2),
        "prep_s": round(prepared - start, 4),
        "fit_s": round(fitted - prepared, 4),
        "seconds": round(perf_counter() - start, 4),
        **diagnostics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", choices=INPUTS, required=True)
    parser.add_argument("--fold", type=int, choices=FOLDS, required=True)
    parser.add_argument("--head", choices=HEADS, required=True)
    opt = parser.parse_args()
    print(json.dumps(run(opt.input, opt.fold, opt.head), sort_keys=True))


if __name__ == "__main__":
    main()
