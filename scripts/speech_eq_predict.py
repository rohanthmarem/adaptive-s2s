import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts import speech_eq_choice as choice
from scripts import speech_eq_data as data
from scripts import v6_width_transfer as transfer
from scripts.v6_cache import digest

BASE = data.PLAN["models"]
EXPANDED = data.PLAN["exploratory_width"]
LOCK = data.DESIGN.with_name("predictions.json")
EXTRA = data.DESIGN.with_name("width_predictions.json")


def bind(expanded):
    if expanded:
        files, folder, receipt = transfer.selected()
        sources = {arm: transfer.model_inputs(arm, receipt) for arm in EXPANDED}
    else:
        files, sources = transfer.calls.sources()
        folder = None
    return (
        sources
        | {
            "predictor": digest(Path(__file__)),
            "shared": digest(Path(transfer.__file__)),
        },
        files,
        folder,
    )


def load_model(name, files, folder):
    if name in EXPANDED:
        return transfer.restore(files, folder, name)
    from scripts.v6_attribute_gpu import load

    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        for key, path in files.items():
            if "/" not in key:
                (root / key).symlink_to(path.resolve())
        trial = json.loads((root / "nv_paths.json").read_bytes())
        growth = json.loads((root / "nv_growth.json").read_bytes())
        return load(root, name, trial, growth).eval()


def forecast(index, name, source, run=None, stop=None):
    if name not in BASE + EXPANDED:
        raise ValueError("Unregistered encoder")
    index_hash = digest(data.INDEX)
    folder = data.ROOT / "predictions" / name
    result = []
    for part in index["shards"]:
        if stop and stop():
            return None
        frames = data.FEATURES / part["name"]
        if (
            frames.parent != data.FEATURES
            or frames.name != part["name"]
            or digest(frames) != part["sha"]
        ):
            raise ValueError("Changed or unexpected frames")
        path = folder / part["name"]
        if not path.is_file():
            if run is None:
                raise ValueError(f"Missing score {path}")
            folder.mkdir(parents=True, exist_ok=True)
            pred = run(frames, {k: part[k] for k in ("name", "sha", "clips", "ticks")})
            transfer.validate(pred, part["clips"])
            transfer.publish(path, pred, index_hash, source)
        result.append(transfer.read(path, index_hash, source, part["clips"]))
        if run and len(result) % 10 == 0:
            print(name, len(result), len(index["shards"]), flush=True)
    values = np.concatenate(result)
    transfer.validate(values, len(index["recordings"]) * 8)
    return values.reshape(-1, 8, 3)


def predict(name, seconds):
    import torch

    from scripts.v6_attribute_gpu import predict as forward

    torch.set_num_threads(1)
    deadline = time.monotonic() + seconds
    index = data.index()
    source, files, folder = bind(name in EXPANDED)
    model = load_model(name, files, folder)
    out = forecast(
        index,
        name,
        source,
        lambda path, part: forward(model, path, part, data.PLAN["batch"], "cpu"),
        stop=lambda: time.monotonic() >= deadline,
    )
    if out is not None:
        print(name, len(out), data.identity(out.tobytes()))


def acoustics(index):
    return np.concatenate(
        [np.asarray(p["stats"], float) for p in index["shards"]]
    ).reshape(-1, 8, 4)


def seal(index, expanded):
    source, _, _ = bind(expanded)
    decisions = {}
    outputs = {}
    if not expanded:
        decisions["probes"] = choice.probes(acoustics(index))
    for name in EXPANDED if expanded else BASE:
        values = forecast(index, name, source)
        outputs[name] = data.identity(values.astype("<f8").tobytes())
        decisions[name] = choice.attributes(values)
    receipt = {
        "selection": source,
        "index": digest(data.INDEX),
        "outputs": outputs,
        "policy": digest(Path(choice.__file__)),
        "decisions": {
            name: {
                label: data.identity(array.tobytes()) for label, array in pred.items()
            }
            for name, pred in decisions.items()
        },
    }
    if expanded:
        receipt["base"] = digest(LOCK)
    return decisions, receipt


def locked(index, expanded=False, freeze=False):
    decisions, receipt = seal(index, expanded)
    transfer.check_seal(EXTRA if expanded else LOCK, receipt, freeze)
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=[*BASE, *EXPANDED, "freeze", "expand"])
    parser.add_argument("--seconds", type=float, default=float("inf"))
    args = parser.parse_args()
    if args.action in ("freeze", "expand"):
        extension = args.action == "expand"
        locked(data.index(), extension, True)
        print(digest(EXTRA if extension else LOCK))
    else:
        predict(args.action, args.seconds)
