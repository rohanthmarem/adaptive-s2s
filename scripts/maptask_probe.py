from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import resource
import sys
import zipfile
from dataclasses import dataclass
from time import perf_counter, perf_counter_ns

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

from scripts.maptask_download import WORK, checksum, read_checked, save
from scripts.maptask_eval import TASKS

DIMENSIONS = {"frames": 42, "v5": 128, "unit232": 320, "medium232": 320, "alpha157": 320}
BASELINES = ("text", "role", "duration", "text_duration_role")
MODELS = (*BASELINES, *DIMENSIONS, "alpha157_shuffled")
PROBES = WORK / "probes"
SEED = 137017


@dataclass(frozen=True, slots=True)
class Row:
    id: str
    role: str
    frames: int
    text: str
    label: int | None


def records(part, task):
    if part not in {"train", "dev", "test"} or task not in TASKS:
        raise ValueError("Unknown split or outcome")
    folder = WORK / part
    info = json.loads((folder / "integrity.json").read_bytes())
    if info["part"] != part:
        raise ValueError("Unexpected partition")
    names = ["metadata", "neutral", "manifest"]
    if part == "train":
        names.append("labels")
    files = [read_checked(folder / (name + ".jsonl"), info["sha256"][name]).splitlines() for name in names]
    rows = []
    for block in zip(*files, strict=True):
        meta, words, audio, *labels = map(json.loads, block)
        if (
            meta["id"] != words["id"]
            or audio["id"] != meta["id"]
            or (labels and labels[0]["id"] != meta["id"])
        ):
            raise ValueError("Broken row identity")
        if any(set(TASKS).intersection(data) for data in (meta, words, audio)):
            raise ValueError("Unexpected label in blinded data")
        y = labels[0][task] if labels else None
        rows.append(Row(meta["id"], meta["role"], meta["frames"], words["text"], y))
    if len(rows) != info["counts"]["moves"] or [r.id for r in rows] != sorted({r.id for r in rows}):
        raise ValueError("Missing or misordered records")
    return rows, info["sha256"]["manifest"]


def events(row, mode):
    if mode not in BASELINES:
        raise ValueError("Unknown baseline")
    words = row.text.split()
    if mode in {"text", "text_duration_role"}:
        yield "surface=" + row.text, 1
        yield "first=" + words[0], 1
        yield "last=" + words[-1], 1
        yield f"length={len(words)}", 1
        for w in set(words):
            yield "unigram=" + w, 1
        for a, b in set(itertools.pairwise(words)):
            yield f"bigram={a} {b}", 1
    if mode in {"role", "text_duration_role"}:
        yield "role=" + row.role, 1
    if mode in {"duration", "text_duration_role"}:
        duration = math.log(row.frames / 20000)
        ticks = row.frames // 1600
        yield "log_time", duration
        yield "log_time_sq", duration**2
        yield f"ticks={ticks}", 1
    if mode == "text_duration_role":
        yield "speaker_role_time=" + row.role, duration
        yield f"role_ticks={row.role}{ticks}", 1
        yield f"role_surface={row.role}{row.text}", 1
        yield "surface_time=" + row.text, duration


def design(rows, mode, vocabulary=None):
    fit = vocabulary is None
    vocab = {} if fit else vocabulary
    indptr = [0]
    indices = []
    values = []
    for row in rows:
        for key, value in sorted(events(row, mode)):
            if fit:
                vocab.setdefault(key, len(vocab))
            if key in vocab:
                indices.append(vocab[key])
                values.append(value)
        indptr.append(len(indices))
    matrix = csr_matrix((values, indices, indptr), shape=(len(rows), len(vocab)), dtype=np.float64)
    return matrix, vocab


def selected_features(stream, count, width, indices):
    version = np.lib.format.read_magic(stream)
    if version not in ((1, 0), (2, 0)):
        raise ValueError("Unsupported array header")
    header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = header(stream)
    if shape != (count, width) or fortran or dtype != np.dtype("<f4"):
        raise ValueError("Expected C-order float32 pooled feature matrix")
    matrix = np.empty((len(indices), width), dtype=np.float32)
    filled = 0
    for lo in range(0, count, 128):
        stop = min(count, lo + 128)
        payload = stream.read((stop - lo) * width * 4)
        data = np.frombuffer(payload, dtype=np.float32).reshape(stop - lo, width)
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite embedding")
        high = int(np.searchsorted(indices, stop))
        matrix[filled:high] = data[indices[filled:high] - lo]
        filled = high
    if filled != len(indices) or stream.read(1):
        raise ValueError("Incomplete or trailing array data")
    return matrix


def load_features(path, kind, rows, manifest, indices):
    if not len(indices) or indices[0] < 0 or indices[-1] >= len(rows) or np.any(np.diff(indices) <= 0):
        raise ValueError("Invalid feature selection")
    width = 4 * DIMENSIONS[kind]
    with np.load(path, allow_pickle=False) as pack:
        if str(pack["manifest"].item()) != manifest:
            raise ValueError("Stale embedding manifest")
        if pack["ids"].tolist() != [r.id for r in rows]:
            raise ValueError("Unordered or missing feature IDs")
        lengths = pack["length"]
        if lengths.dtype != np.dtype("<i8") or not np.array_equal(lengths, [r.frames // 1600 for r in rows]):
            raise ValueError("Unexpected complete tick lengths")
        encoder = str(pack["encoder"].item())
        frontend = str(pack["frontend"].item())
        if not encoder or not frontend or pack["schema"].item() != 1:
            raise ValueError("Missing encoder revision")
    with zipfile.ZipFile(path) as z, z.open("features.npy") as f:
        matrix = selected_features(f, len(rows), width, indices)
    return matrix, (encoder, frontend)


def standardize(matrix, params=None):
    if params is None:
        center = matrix.mean(axis=0, dtype=np.float64)
        second = np.einsum("ij,ij->j", matrix, matrix, dtype=np.float64) / len(matrix)
        scale = np.sqrt(np.maximum(0, second - center**2))
        scale[scale < 1e-6] = 1
        params = center.astype(np.float32), scale.astype(np.float32)
    center, scale = params
    matrix -= center
    matrix /= scale
    np.clip(matrix, -6, 6, out=matrix)
    matrix *= math.sqrt(16 / matrix.shape[1])
    return params


def margins(coef, sparse, dense):
    pivot = sparse.shape[1] + 1
    values = sparse @ coef[1:pivot] + coef[0]
    if dense is not None:
        values += dense @ coef[pivot:].astype(np.float32)
    return values


def objective(coef, sparse, dense, labels, weights):
    scores = margins(coef, sparse, dense)
    penalty = 0.5 * np.dot(coef[1:], coef[1:])
    loss = float(np.dot(weights, np.logaddexp(0, scores) - labels * scores) + penalty)
    error = (expit(scores) - labels) * weights
    grad = coef.copy()
    pivot = sparse.shape[1] + 1
    grad[0] = error.sum()
    grad[1:pivot] += sparse.T @ error
    if dense is not None:
        grad[pivot:] += dense.T @ error.astype(np.float32)
    return loss, grad


def fit(sparse, dense, labels):
    counts = np.bincount(labels, minlength=2)
    if len(counts) != 2 or min(counts) == 0:
        raise ValueError("Both observed classes required")
    weights = len(labels) / (2 * counts[labels])
    width = sparse.shape[1] + 1 + (0 if dense is None else dense.shape[1])
    result = minimize(
        objective,
        np.zeros(width),
        args=(sparse, dense, labels, weights),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-9, "maxcor": 7},
    )
    if not np.isfinite(result.x).all() or not math.isfinite(result.fun):
        raise ValueError("Invalid fitted weights")
    return result.x, {
        "iterations": int(result.nit),
        "success": bool(result.success),
        "max_abs_gradient": float(np.abs(result.jac).max()),
        "objective": float(result.fun),
    }


def score_times(rows, mode, vocabulary, matrix, params, coef, expected):
    sampled = []
    actual = []
    n = min(512, len(rows))
    for i in [0] * 8 + list(range(n)):
        start = perf_counter_ns()
        features, _ = design([rows[i]], mode, vocabulary)
        incoming = None
        if matrix is not None:
            incoming = matrix[i : i + 1].copy()
            standardize(incoming, params)
        margin = float(margins(coef, features, incoming)[0])
        sampled.append((perf_counter_ns() - start) / 1000)
        actual.append(margin)
    if not np.allclose(actual[8:], expected[:n], atol=1e-4, rtol=1e-5):
        raise ValueError("Individual score disagrees with batched logits")
    p50, p95, p99 = np.percentile(sampled[8:], [50, 95, 99])
    return {"n": n, "p50": round(float(p50), 3), "p95": round(float(p95), 3), "p99": round(float(p99), 3)}


def fit_predict(part, task, model, *, latency=False):
    if part not in {"dev", "test"} or task not in TASKS or model not in MODELS:
        raise ValueError("Invalid evaluation request")
    started = perf_counter()
    rows, train_manifest = records("train", task)
    active = np.array([i for i, r in enumerate(rows) if r.label is not None], dtype=np.int64)
    train = [rows[i] for i in active]
    labels = np.array([r.label for r in train], dtype=np.int64)
    shuffled = model.endswith("_shuffled")
    if shuffled:
        labels = np.random.Generator(np.random.PCG64(SEED)).permutation(labels)
    kind = model.removesuffix("_shuffled")
    baseline = kind if kind in BASELINES else "text_duration_role"
    sparse, vocabulary = design(train, baseline)
    stats = {
        "train_n": len(train),
        "train_positive": int(labels.sum()),
        "train_manifest": train_manifest,
        "train_labels": checksum(WORK / "train" / "labels.jsonl"),
        "columns": len(vocabulary),
        "shuffled": shuffled,
    }
    matrix = None
    params = None
    if kind in DIMENSIONS:
        train_path = WORK / "embeddings" / "train" / (kind + ".npz")
        matrix, version = load_features(train_path, kind, rows, train_manifest, active)
        stats.update(encoder=version[0], frontend=version[1], train_features=checksum(train_path))
        params = standardize(matrix)
    del rows
    preprocessed = perf_counter()
    coef, optimization = fit(sparse, matrix, labels)
    fitted = perf_counter()
    del matrix, train, sparse
    stats.update(optimization=optimization, coef=hashlib.sha256(coef.tobytes()).hexdigest())
    held, held_manifest = records(part, task)
    test_sparse, _ = design(held, baseline, vocabulary)
    stats.update(held_manifest=held_manifest, held_n=len(held))
    test_matrix = None
    speed_matrix = None
    if kind in DIMENSIONS:
        held_path = WORK / "embeddings" / part / (kind + ".npz")
        test_matrix, revision = load_features(held_path, kind, held, held_manifest, np.arange(len(held)))
        if revision != version:
            raise ValueError("Mismatched encoder revisions")
        stats["held_features"] = checksum(held_path)
        if latency:
            speed_matrix = test_matrix[:512].copy()
        standardize(test_matrix, params)
    ready = perf_counter()
    outputs = margins(coef, test_sparse, test_matrix)
    stop = perf_counter()
    if not np.isfinite(outputs).all():
        raise ValueError("Invalid held scores")
    scores = {r.id: float(x) for r, x in zip(held, outputs, strict=True)}
    timing = {
        "prep_train": preprocessed - started,
        "fit": fitted - preprocessed,
        "prep_held": ready - fitted,
        "score": stop - ready,
    }
    if latency:
        timing["interactive"] = score_times(held, baseline, vocabulary, speed_matrix, params, coef, outputs)
    return {"task": task, "model": model, "part": part, "stats": stats, "scores": scores}, timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--latency", action="store_true")
    args = parser.parse_args()
    item, timing = fit_predict(args.split, args.task, args.model, latency=args.latency)
    latency = timing.pop("interactive", None)
    path = PROBES / args.split / args.task / (args.model + ".json")
    save(path, (json.dumps(item, allow_nan=False, sort_keys=True) + "\n").encode())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / (1 << 20) if sys.platform == "darwin" else peak / 1024
    print(
        json.dumps(
            {
                "part": args.split,
                "task": args.task,
                "model": args.model,
                "sha256": checksum(path),
                "seconds": {k: round(v, 5) for k, v in timing.items()},
                "peak_mib": round(peak_mb, 2),
                "individual_us": latency,
                **item["stats"]["optimization"],
            },
            allow_nan=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
