import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import log_softmax

from scripts import v6_transfer_data as data
from scripts.v6_cache import digest
from scripts.v6_transfer_body import repack


def weights(corpus):
    if corpus.ndim != 1 or set(corpus) != {"cremad", "ravdess"}:
        raise ValueError("Two acoustic domains required")
    return np.where(
        corpus == "cremad",
        0.5 / np.sum(corpus == "cremad"),
        0.5 / np.sum(corpus == "ravdess"),
    )


def risk(logits, votes, corpus):
    losses = -(log_softmax(logits, axis=1) * votes).sum(1)
    return float(weights(corpus) @ losses)


def apply(pair, features):
    matrix, bias = pair
    return features @ matrix.T + bias


def head(pair):
    matrix, bias = pair
    layer = torch.nn.Linear(matrix.shape[1], matrix.shape[0])
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(matrix))
        layer.bias.copy_(torch.from_numpy(bias))
    return layer


def solve(features, target, corpus, penalty):
    if (
        features.ndim != 2
        or target.shape != (len(features), 8)
        or corpus.shape != (len(features),)
        or not np.isfinite(features).all()
        or (target < 0).any()
        or not np.allclose(target.sum(1), 1, atol=5e-4)
        or penalty <= 0
        or not np.isfinite(penalty)
    ):
        raise ValueError("Bad training data")
    cost = weights(corpus)[:, None]
    y = target.astype(np.float64)
    y /= y.sum(1, keepdims=True)
    x = np.array(features, dtype=np.float64, order="C", copy=True)
    center = cost.ravel() @ x
    x -= center
    scale = np.maximum(np.sqrt(np.einsum("ij,ij,i->j", x, x, cost.ravel())), 0.01)
    x /= scale

    curvature = x.T @ (x * cost) / y.shape[1]
    curvature.flat[:: x.shape[1] + 1] += penalty
    factor = cholesky(curvature, lower=True)

    def unpack(params):
        w = solve_triangular(factor, params[:-8].reshape(-1, 8), lower=True, trans="T")
        return w, params[-8:]

    def objective(params):
        w, b = unpack(params)
        logp = log_softmax(x @ w + b, axis=1)
        diff = (np.exp(logp) - y) * cost
        loss = -(cost * y * logp).sum() + penalty * 0.5 * (w * w).sum()
        grad = x.T @ diff + penalty * w
        grad = solve_triangular(factor, grad, lower=True)
        return loss, np.concatenate((grad.ravel(), diff.sum(0)))

    fit = minimize(
        objective,
        np.zeros((x.shape[1] + 1) * 8),
        method="L-BFGS-B",
        jac=True,
        options={
            "ftol": 1e-9,
            "gtol": 1e-6,
            "maxiter": data.SPEC["train"]["maximum_iterations"],
        },
    )
    gradient = factor @ fit.jac[:-8].reshape(-1, 8)
    report = {
        "coordinates": "cholesky_of_penalized_uniform_fisher",
        "iterations": int(fit.nit),
        "converged": bool(fit.success),
        "gradient": float(max(np.abs(gradient).max(), np.abs(fit.jac[-8:]).max())),
        "loss": float(fit.fun),
    }
    if not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):
        raise ValueError("Nonfinite affine classifier")
    weights_raw, bias = unpack(fit.x)
    w = weights_raw.T / scale
    return (w, bias - w @ center), report


def targets():
    with np.load(data.DEV, allow_pickle=False) as z:
        if (
            set(z["classes"]) != {6, 8}
            or np.any(z["y"] >= z["classes"])
            or np.any(z["y"] < 0)
        ):
            raise ValueError("Different acted label schema")
        return (
            z["train"],
            np.eye(8)[z["y"]],
            z["votes"].astype(float),
            np.where(z["classes"] == 6, "cremad", "ravdess"),
        )


def grid(storage, name):
    from v6_evaluate import calibrate, calibrated

    train, actor, listener, corpus = targets()
    valid = ~train
    y = 0.7 * listener[valid] + 0.3 * actor[valid]
    with np.load(storage, allow_pickle=False) as arrays:
        for reader in data.SPEC["pools"][name]:
            x = arrays[reader]
            if len(x) != len(train):
                raise ValueError("Wrong number of training rows")
            for penalty in data.SPEC["train"]["l2"]:
                fits = [
                    solve(x[train], t[train], corpus[train], penalty)
                    for t in (actor, listener)
                ]
                params = [f[0] for f in fits]
                estimates = [apply(linear, x[valid]) for linear in params]
                config = calibrate(*estimates, y, corpus[valid])
                logits = calibrated(*estimates, config)
                loss = risk(logits, y, corpus[valid])
                print(
                    reader,
                    penalty,
                    round(loss, 6),
                    [f[1]["iterations"] for f in fits],
                    flush=True,
                )
                yield (
                    {
                        "reader": reader,
                        "penalty": penalty,
                        "loss": loss,
                        "calibration": config,
                        "fits": [result for _, result in fits],
                    },
                    params,
                )


def train(name):
    data.require_inputs()
    model, source = data.restore(name)
    location = data.features(name, model, source)
    work = location.parent
    origin = data.provenance(name, source)
    original = data.PLAN.with_name(f"release_{name}_dev.json")
    if original.exists():
        raise FileExistsError(original)
    trials = list(grid(location, name))
    winner = min(range(len(trials)), key=lambda i: trials[i][0]["loss"])
    choice, params = trials[winner]
    if not all(f["converged"] for f in choice["fits"]):
        raise ValueError("Selected affine fit did not converge")
    checkpoint = repack(
        model, choice["reader"], *(head(p) for p in params), choice["calibration"]
    )
    checkpoint["model"] = name
    checkpoint["transfer"] = origin
    destination = work / "encoder.pt"
    torch.save(checkpoint, destination)
    training = targets()[0]
    result = {
        "model": name,
        "training": int(training.sum()),
        "validation": int((~training).sum()),
        "source": origin,
        "script": digest(Path(__file__)),
        "features": digest(location),
        "grid": [r for r, _ in trials],
        "selected": winner,
        "weights": digest(destination),
    }
    (work / "dev.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        name,
        winner,
        choice["reader"],
        choice["penalty"],
        choice["loss"],
        digest(destination),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=data.SPEC["models"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.arm)
