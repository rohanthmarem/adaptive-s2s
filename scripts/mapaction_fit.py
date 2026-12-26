from __future__ import annotations

import argparse
import gc
import json
from time import perf_counter, perf_counter_ns

import numpy as np

from scripts.mapaction_data import (
    FOLDS,
    PIN,
    SPEC,
    code,
    divide,
    identities,
    report,
    rows,
    score_path,
)
from scripts.mapaction_design import (
    INPUTS,
    TABLE,
    apply,
    branches,
    change,
    columns,
    dense,
    donors,
    normalization,
    sparse,
)
from scripts.mapaction_model import fit, margins, predict
from scripts.maptask_download import checksum


def provenance(arm, group):
    return {
        "protocol": PIN,
        "inputs": INPUTS,
        "arm": arm,
        "group": group,
        "code": code(("mapaction_model", "mapaction_fit", "mapaction_design")),
    }


def persist(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(arrays) or any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                raise ValueError("Cannot replace an existing model")
    else:
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
        tmp.replace(path)
    return checksum(path)


def time_rows(models, x, z, batch, joint):
    samples = []
    for i in range(min(272, len(x))):
        a, b = z.indptr[i : i + 2]
        idx = z.indices[a:b]
        data = z.data[a:b]
        row = x[i]
        start = perf_counter_ns()
        outputs = []
        for wa, ws, bias, w, c in models:
            hidden = np.tanh(row @ wa + data @ ws[idx] + bias)
            outputs.append(margins((hidden @ w + c)[None, :], joint)[0])
        value = np.mean(outputs, axis=0)
        elapsed = perf_counter_ns() - start
        if not np.allclose(value, batch[:, i].mean(0), atol=1e-4, rtol=2e-5):
            raise ValueError("Single row differs from batch")
        if i >= 16:
            samples.append(elapsed / 1000)
    return [len(samples), *np.percentile(samples, [50, 95, 99]).tolist()]


def run(arm, group):
    path = score_path(arm, group)
    mode = SPEC["arms"][arm][-1]
    joint = mode != "direct"
    train = rows("train")
    fit_indices, held = divide(train, group, identities(train))
    subsets = TABLE["folds"][str(group)]
    if len(fit_indices) != subsets["fit"] or len(held) != subsets["held"]:
        raise ValueError("Fold mismatch")
    active = columns(arm, fit_indices)
    z = sparse("train", fit_indices, active)
    x, d = dense(train, "train", arm, group, fit_indices)
    norm = normalization(x, d)
    apply(x, norm)
    fitting = [train[i] for i in fit_indices]
    models = []
    traces = []
    start = perf_counter()
    for seed in SPEC["model"]["seeds"]:
        model, trace = fit(x, z, fitting, mode, seed)
        models.append(model)
        traces.append(trace)
    fit_s = perf_counter() - start
    del fitting, z, x
    gc.collect()
    if group:
        part = "train"
        data = train
    else:
        part = "dev"
        del train
        data = rows("dev")
        held = list(range(len(data)))
    outputs = {}
    orders = donors() if not group and arm == "full" else {}
    ids = [data[i]["id"] for i in held]
    raw, metadata = dense(data, part, arm, group, held)
    if d != metadata:
        raise ValueError("Metadata width mismatch")
    latency = None
    for variant in branches(arm, group):
        z = sparse(part, held, active, variant)
        x = apply(change(raw, d, variant, orders), norm)
        logits = [predict(m, x, z) for m in models]
        values = np.stack([margins(value, joint) for value in logits])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite readout")
        if variant == "dev":
            latency = time_rows(models, x, z, values, joint)
        if variant in ("dev", "held"):
            combined = np.mean(logits, axis=0)
            outputs["coarse"] = np.argmax(combined[:, :3], axis=1)
            outputs["auxiliary"] = np.argmax(combined[:, 3:16], axis=1) if joint else np.full(len(x), -1)
        outputs[variant] = values
        del x, z
    weights = {f"seed{i}_{j}": value for i, m in enumerate(models) for j, value in enumerate(m)}
    stamp = json.dumps(provenance(arm, group), sort_keys=True)
    model_hash = persist(
        path.with_suffix(".weights.npz"),
        **weights,
        **active,
        center=norm[0],
        factor=norm[1],
        bounds=norm[2],
        metadata=d,
        stamp=stamp,
    )
    digest = persist(path, ids=ids, stamp=stamp, weights=model_hash, loss=traces, **outputs)
    return {
        "arm": arm,
        "group": group,
        "sha256": digest,
        "weights": model_hash,
        "fit_s": round(fit_s, 5),
        "timed_head_us": latency,
        "n": len(ids),
        "initial": [round(t[0], 4) for t in traces],
        "last": [round(t[-1], 4) for t in traces],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=SPEC["arms"])
    parser.add_argument("group", type=int, choices=FOLDS)
    args = parser.parse_args()
    start = perf_counter()
    report(start, **run(args.arm, args.group))
