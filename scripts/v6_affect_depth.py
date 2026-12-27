import argparse
import json
from pathlib import Path

import numpy as np
import torch
from v6_evaluate import calibrate, calibrated

from adaptive_s2s.affect_depth import VIEWS, DepthReader, pool_ticks
from adaptive_s2s.affect_runtime import load_model
from scripts import v6_italian_data as italian
from scripts import v6_rav_ratings_data as votes
from scripts import v6_rav_ratings_fit as corrected
from scripts import v6_transfer_data as data
from scripts import v6_transfer_fit as fit
from scripts import v6_transfer_score as release
from scripts.v6_cache import cached, digest, save

EXP = release.EXPERIMENT
ROOT = data.BASE / "depth"
PLAN = EXP / "depth_plan.json"
SPEC = json.loads(PLAN.read_bytes())
DEV = EXP / "depth_dev.json"
PREDICTIONS = EXP / "depth_predictions.json"
ARMS = SPEC["models"]
MODULE = Path("src/adaptive_s2s/affect_depth.py")


def check():
    if votes.committed(PLAN) != SPEC or SPEC["readout"]["l2"] != data.SPEC["train"]["l2"]:
        raise ValueError("Depth study has changed")
    for name, expected in SPEC["files"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Depth input changed: {name}")
    votes.verified()


def reader(arm):
    model = load_model(torch.load(release.pinned(arm), map_location="cpu", weights_only=True))
    return DepthReader(model)


def stamp(arm):
    return {
        "model": arm,
        "weights": digest(release.pinned(arm)),
        "protocol": digest(PLAN),
        "script": digest(Path(__file__)),
        "reader": digest(MODULE),
        "training": digest(data.DEV),
        "ratings": digest(votes.DEVELOPMENT),
    }


@torch.inference_mode()
def extract(net, rows, limit=800):
    lengths = np.array([len(row) // 4 for row in rows], dtype=np.int64)
    if not len(rows) or lengths.min() < 1 or any(len(r) % 4 for r in rows) or limit < 1:
        raise ValueError("Expected one or more complete ticks per clip")
    storage = {k: np.empty((len(rows), net.norm.weight.numel() * 2), np.float32) for k in VIEWS}
    order = np.argsort(lengths, kind="stable")
    start = 0
    while start < len(rows):
        stop = start + 1
        while stop < len(rows) and (stop - start + 1) * lengths[order[stop]] <= limit:
            stop += 1
        idx = order[start:stop]
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.as_tensor(rows[i], dtype=torch.float32) for i in idx], batch_first=True
        )
        hidden, _ = net(x)
        sizes = torch.from_numpy(lengths[idx])
        for k in VIEWS:
            storage[k][idx] = pool_ticks(hidden[k], sizes).numpy()
        start = stop
    return storage


def choose(grid):
    if [(g["view"], g["l2"]) for g in grid] != [
        (v, l) for v in VIEWS for l in SPEC["readout"]["l2"]
    ] or any(not np.isfinite(g["loss"]) for g in grid):
        raise ValueError("Incomplete layer selection")

    def best(keys):
        return min(
            (i for i, g in enumerate(grid) if g["view"] in keys), key=lambda i: grid[i]["loss"]
        )

    return {v: best([v]) for v in VIEWS} | {
        "exit": best(("early", "middle")),
        "select": best(VIEWS),
    }


def train(storage):
    train, acted, _, heard, corpus = corrected.arrays()
    if [int(train.sum()), int((~train).sum())] != [
        SPEC["source"][key] for key in ("training", "validation")
    ]:
        raise ValueError("Unexpected English split")
    group = corpus[~train]
    goal = 0.7 * heard[~train] + 0.3 * acted[~train]
    grid = []
    affine = []
    for view in VIEWS:
        x = storage[view]
        for l2 in SPEC["readout"]["l2"]:
            solved = [
                fit.solve(x[train], target[train], corpus[train], l2) for target in (acted, heard)
            ]
            params = [(w.astype(np.float32), b.astype(np.float32)) for (w, b), _ in solved]
            logits = [fit.apply(pair, x[~train]) for pair in params]
            config = calibrate(*logits, goal, group)
            pred = calibrated(*logits, config)
            entry = {
                "view": view,
                "l2": l2,
                "fits": [r for _, r in solved],
                "calibration": config,
                "loss": fit.risk(pred, goal, group),
                "listener": fit.risk(pred, heard[~train], group),
            }
            grid.append(entry)
            affine.append(params)
            print(view, l2, round(entry["loss"], 6), flush=True)
    selected = choose(grid)
    heads = {}
    for view in VIEWS:
        index = selected[view]
        if not all(f["converged"] for f in grid[index]["fits"]):
            raise ValueError("Selected fit did not converge")
        for k, (w, b) in zip(("actor", "listener"), affine[index], strict=True):
            heads[f"{view}.{k}.weight"] = w
            heads[f"{view}.{k}.bias"] = b
    return {"grid": grid, "selected": selected}, heads


def fit_arm(arm):
    net = reader(arm)
    base = ROOT / arm
    source = stamp(arm)
    features = base / "features.npz"
    if not cached(features, source):
        rows = [x.astype(np.float32) / 31.75 for x in data.development()]
        save(features, source, extract(net, rows))
    with np.load(features, allow_pickle=False) as store:
        selection, heads = train(store)
    prefix = np.cumsum([sum(p.numel() for p in layer.parameters()) for layer in net.layers])
    fixed = sum(p.numel() for p in net.parameters()) - int(prefix[-1])
    cost = {
        v: int(fixed + prefix[n - 1] + heads[f"{v}.actor.weight"].size + 8)
        for n, v in zip((*net.depths, len(net.layers)), VIEWS, strict=True)
    }
    stamp_head = source | {
        "features": digest(features),
        "selection": selection,
        "depths": list(net.depths),
        "parameters_with_folded_head": cost,
    }
    save(base / "heads.npz", stamp_head, heads)


def freeze():
    locked = {}
    for arm in ARMS:
        base = ROOT / arm
        heads = base / "heads.npz"
        state = json.loads(heads.with_suffix(".json").read_bytes())["inputs"]
        source = stamp(arm)
        features = base / "features.npz"
        if (
            any(state[k] != v for k, v in source.items())
            or not cached(features, source)
            or state["features"] != digest(features)
            or not cached(heads, state)
            or choose(state["selection"]["grid"]) != state["selection"]["selected"]
        ):
            raise ValueError("Unverified selection")
        locked[arm] = state | {"heads": digest(heads)}
    votes.write_once(DEV, locked)


def predict_arrays(storage, head, selection):
    output = {}
    for view in VIEWS:
        config = selection["grid"][selection["selected"][view]]["calibration"]
        logits = [
            fit.apply((head[f"{view}.{k}.weight"], head[f"{view}.{k}.bias"]), storage[view])
            for k in ("actor", "listener")
        ]
        output[f"{view}.actor"] = logits[0]
        output[f"{view}.live"] = calibrated(*logits, config)
    return output


FRAMES = votes.META.with_name("affect_x20_f16.npy")
MASK = votes.META.with_name("affect_mask.npy")


def held_source():
    records = json.loads(votes.META.read_bytes())
    frames = np.load(FRAMES, mmap_mode="r", allow_pickle=False)
    counts = np.load(MASK, allow_pickle=False).sum(1)
    if not np.array_equal(counts, [row["n_ticks"] for row in records]) or frames.shape[0] != len(
        records
    ):
        raise ValueError("Unaligned acoustic features")
    return [
        np.array(frames[i, : 4 * counts[i]], np.float32)
        for i, r in enumerate(records)
        if r["fold"] == -1
    ]


def source_inputs():
    return {
        "dev": digest(DEV),
        "ids": digest(votes.META),
        "frames": digest(FRAMES),
        "ticks": digest(MASK),
    }


def forecast(arm):
    locked = votes.committed(DEV)[arm]
    base = ROOT / arm
    head = base / "heads.npz"
    if digest(head) != locked["heads"] or any(locked[k] != v for k, v in stamp(arm).items()):
        raise ValueError("Depth weights changed")
    net = reader(arm)
    receipt = source_inputs() | {"arm": arm}
    with np.load(head, allow_pickle=False) as weights:

        def emit(path, rows, inputs):
            scores = predict_arrays(extract(net, rows), weights, locked["selection"])
            save(path, inputs, scores)

        path = base / "source.npz"
        if not cached(path, receipt):
            emit(path, held_source(), receipt)
        with italian.archive() as z:
            files = italian.order(z)
        for shard, _, meta in italian.source(files):
            path = base / "italian" / shard.name
            inputs = receipt | {"shard": digest(shard), "metadata": meta}
            if not cached(path, inputs):
                with np.load(shard, allow_pickle=False) as raw:
                    rows = np.split(raw["frames"], 4 * np.cumsum(raw["ticks"])[:-1])
                    emit(path, rows, inputs)


def seals():
    dev = votes.committed(DEV)
    with italian.archive() as z:
        files = italian.order(z)
    blocks = [
        (shard, len(block), {"shard": digest(shard), "metadata": meta})
        for shard, block, meta in italian.source(files)
    ]
    result = source_inputs()
    output = {}
    for arm in ARMS:
        if any(dev[arm][k] != v for k, v in stamp(arm).items()):
            raise ValueError("Depth source mismatch")
        base = ROOT / arm
        paths = [(base / "source.npz", sum(SPEC["source"]["test"]), {})] + [
            (base / "italian" / shard.name, n, m) for shard, n, m in blocks
        ]
        for path, n, meta in paths:
            if not cached(path, result | {"arm": arm} | meta):
                raise ValueError("Forecast unavailable or stale")
            with np.load(path, allow_pickle=False) as z:
                if set(z.files) != {f"{v}.{k}" for k in ("actor", "live") for v in VIEWS} or any(
                    a.shape != (n, 8) or not np.isfinite(a).all() for a in z.values()
                ):
                    raise ValueError("Invalid depth output")
            output[str(path.relative_to(ROOT))] = digest(path)
    return result | {"arrays": output}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("fit", "freeze", "predict", "seal"))
    cli.add_argument("arm", choices=ARMS, nargs="?")
    args = cli.parse_args()
    if (args.action in ("fit", "predict")) != (args.arm is not None):
        cli.error("Specify a model only for fit or predict")
    check()
    if args.action == "freeze":
        freeze()
    elif args.action == "seal":
        votes.write_once(PREDICTIONS, seals())
    elif args.action == "fit":
        fit_arm(args.arm)
    else:
        forecast(args.arm)
