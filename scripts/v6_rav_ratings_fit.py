import argparse
import json
from pathlib import Path

import numpy as np

from scripts import v6_rav_ratings_data as data
from scripts.v6_cache import digest


def replace(ids, votes, names, key):
    selected = np.flatnonzero(names == "ravdess")
    if set(key) != {ids[i] for i in selected} or len(set(ids)) != len(ids):
        raise ValueError("Different development voices")
    new = np.array(votes, dtype=float, copy=True)
    for i in selected:
        y = key[ids[i]]
        values = np.asarray(y if y is not None else np.full(8, 1 / 8))
        if values.shape != (8,) or values.min() < 0 or not np.isclose(values.sum(), 1):
            raise ValueError("Invalid vote mass")
        new[i] = values
    return new


def choose(grid, legacy):
    keys = [(r["reader"], r["penalty"]) for r in grid]
    if len(keys) != len(set(keys)) or not all(np.isfinite(r["loss"]) for r in grid):
        raise ValueError("Invalid candidate grid")
    return {
        "fixed": keys.index((legacy["reader"], legacy["penalty"])),
        "search": min(range(len(grid)), key=lambda i: grid[i]["loss"]),
    }


def path(stage, label):
    return data.EXPERIMENT / f"rav_ratings_{stage}_{label}.json"


def weights_path(name):
    return data.ROOT / f"{name}_heads.npz"


def parent(name):
    import torch

    from scripts import v6_transfer_score as release

    original = data.committed(data.EXPERIMENT / f"release_{name}_dev.json")
    check = torch.load(release.pinned(name), map_location="cpu", weights_only=True)
    return original, check


def parameters(state):
    return [
        (state[f"{kind}.1.weight"].numpy(), state[f"{kind}.1.bias"].numpy())
        for kind in ("head", "listener")
    ]


def arrays():
    from scripts import v6_transfer_data as features
    from scripts import v6_transfer_fit as fit

    training, actor, votes, corpus = fit.targets()
    with np.load(features.DEV, allow_pickle=False) as z:
        ids = z["ids"].tolist()
    records = {r["id"]: r for r in data.records().values()}
    for i in np.flatnonzero(corpus == "ravdess"):
        item = records[ids[i]]
        if (
            item["split"] != ("train" if training[i] else "validation")
            or item["label"] != actor[i].argmax()
        ):
            raise ValueError("Unexpected sample or partition")
    ratings = replace(ids, votes, corpus, json.loads(data.DEVELOPMENT.read_bytes()))
    return training, actor, votes, ratings, corpus


def train(name):
    from v6_evaluate import calibrate, calibrated

    from scripts import v6_transfer_data as features
    from scripts import v6_transfer_fit as fit

    original, check = parent(name)
    location = features.features(name, None, original["source"]["weights"])
    if digest(location) != original["features"]:
        raise ValueError("Different training representation")
    chosen = original["grid"][original["selected"]]
    train, actor, votes, ratings, corpus = arrays()
    valid = ~train
    reference = 0.7 * ratings[valid] + 0.3 * actor[valid]
    domains = corpus[valid]

    def assess(scores, config):
        live = calibrated(*scores, config)
        return {
            "loss": fit.risk(live, reference, domains),
            "ratings": fit.risk(live, ratings[valid], domains),
            "legacy_target": fit.risk(
                live, 0.7 * votes[valid] + 0.3 * actor[valid], domains
            ),
            "calibration": config,
        }

    def recalibrate(scores):
        return assess(scores, calibrate(*scores, reference, domains))

    legacy = parameters(check["weights"])
    grid = []
    heads = []
    with np.load(location, allow_pickle=False) as z:
        scores = [fit.apply(w, z[chosen["reader"]][valid]) for w in legacy]
        baseline = assess(scores, check["calibration"])
        if abs(baseline["legacy_target"] - chosen["loss"]) > 2e-5:
            raise ValueError("Release calibration replay failed")
        calibration = recalibrate(scores)
        for reader in features.SPEC["pools"][name]:
            x = z[reader]
            for penalty in features.SPEC["train"]["l2"]:
                setting = {"reader": reader, "penalty": penalty}
                fixed = all(chosen[k] == v for k, v in setting.items())
                if fixed:
                    acted, report = legacy[0], chosen["fits"][0]
                else:
                    acted, report = fit.solve(
                        x[train], actor[train], corpus[train], penalty
                    )
                listener, fitted = fit.solve(
                    x[train], ratings[train], corpus[train], penalty
                )
                params = [
                    (m.astype(np.float32), b.astype(np.float32))
                    for m, b in (acted, listener)
                ]
                row = recalibrate([fit.apply(p, x[valid]) for p in params])
                grid.append(setting | row | {"fits": [report, fitted]})
                heads.append(params)
                print(name, reader, penalty, round(row["loss"], 6), flush=True)
    selected = choose(grid, chosen)
    output = {}
    for mode, index in selected.items():
        if not all(r["converged"] for r in grid[index]["fits"]):
            raise ValueError("Unconverged classifier")
        for kind, pair in zip(("head", "listener"), heads[index], strict=True):
            for key, value in zip(("weight", "bias"), pair, strict=True):
                output[f"{mode}.{kind}.{key}"] = value
    with weights_path(name).open("wb") as f:
        np.savez(f, **output)
    return {
        "model": name,
        "parent": original["weights"],
        "features": original["features"],
        "legacy": baseline,
        "calibration": calibration,
        "grid": grid,
        "chosen": selected,
        "heads": digest(weights_path(name)),
    }


def freeze(stage):
    from scripts import v6_transfer_data as features

    data.verified()
    features.require_inputs()
    destination = path(stage, "dev")
    if destination.exists():
        raise FileExistsError(destination)
    models = {name: train(name) for name in data.SPEC["stages"][stage]}
    record = {"key": digest(data.LOCK), "fit": digest(Path(__file__)), "models": models}
    data.write_once(destination, record)


def verified(stage):
    data.verified()
    lock = data.committed(path(stage, "dev"))
    if (
        lock["fit"] != digest(Path(__file__))
        or lock["key"] != digest(data.LOCK)
        or list(lock["models"]) != data.SPEC["stages"][stage]
    ):
        raise ValueError("Changed listener development lock")
    for name, item in lock["models"].items():
        src = data.committed(data.EXPERIMENT / f"release_{name}_dev.json")
        if (
            item["parent"] != src["weights"]
            or item["model"] != name
            or item["features"] != src["features"]
            or item["chosen"] != choose(item["grid"], src["grid"][src["selected"]])
            or item["heads"] != digest(weights_path(name))
        ):
            raise ValueError("Changed parent or listener readout")
    return lock["models"]


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=data.SPEC["stages"])
    torch.set_num_threads(1)
    freeze(cli.parse_args().stage)
