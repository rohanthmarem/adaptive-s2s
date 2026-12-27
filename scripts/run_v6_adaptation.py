import argparse
import ast
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np

from scripts import v6_study_job as remote
from scripts import v6_transfer_score as release
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

ROOT = release.WORK.parent / "adaptation"
PLAN = release.EXPERIMENT / "adaptation_plan.json"
SPEC = json.loads(PLAN.read_bytes())
LOCK = PLAN.with_name("adaptation_dev.json")
PROGRAM = "v6_adaptation_gpu.py"
COLUMNS = ("ticks", "frames", "classes", "train", "votes", "y")


def export(folder):
    source = [
        "import numpy as np",
        "from scipy.special import log_softmax, softmax",
        "from scipy.optimize import minimize",
    ]
    for filename, names in [
        ("v6_evaluate.py", ["calibrate", "calibrated"]),
        ("v6_transfer_fit.py", ["weights", "risk"]),
    ]:
        raw = Path(__file__).with_name(filename).read_text()
        defs = {
            node.name: node
            for node in ast.parse(raw).body
            if isinstance(node, ast.FunctionDef)
        }
        source.extend(ast.get_source_segment(raw, defs[k]) for k in names)
    path = folder / "adapted_metric.py"
    path.write_text("\n\n".join(source) + "\n")
    return path


def initial(name):
    if name not in SPEC["models"]:
        raise ValueError("Unknown parent model")
    manifest = release.EXPERIMENT / SPEC["initial"].format(model=name)
    path = release.pinned(name)
    dev = json.loads(manifest.read_bytes())
    return path, {
        "lock": digest(manifest),
        "loss": dev["grid"][dev["selected"]]["loss"],
        "weights": dev["weights"],
    }


def examples(path, target):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in COLUMNS}
    n = len(data["ticks"])
    train = data["train"]
    if train.dtype.kind != "b" or train.shape != (n,) or not train.any() or train.all():
        raise ValueError("Missing training partition")
    np.savez(target, **data)
    return {"train": int(train.sum()), "validation": int((~train).sum())}


def keys():
    return [
        (k, mode, seed)
        for k in SPEC["models"]
        for seed in SPEC["train"]["seeds"]
        for mode in SPEC["train_modes"]
    ]


def prepare(folder, job):
    from scripts import v6_transfer_data as data

    data.require_inputs()
    packed = folder / "examples.npz"
    counts = examples(data.DEV, packed)
    if counts != {"train": 5778, "validation": 1328}:
        raise ValueError("Unexpected release panel")
    script = Path(__file__).with_name(PROGRAM)
    sources = {
        PROGRAM: script,
        "streaming_affect.py": Path("src/adaptive_s2s/streaming_affect.py"),
        "adapted_metric.py": export(folder),
        PLAN.name: PLAN,
        "examples.npz": packed,
    }
    parents = {}
    for name in SPEC["models"]:
        sources[name + ".pt"], parents[name] = initial(name)
    request = {
        "job": job,
        "files": {k: digest(p) for k, p in sources.items()},
        "counts": counts,
        "parents": parents,
        "code": digest(Path(__file__)),
    }
    return sources, request


def validate_grid(report, forecasts, reference, train, check, targets, corpus):
    calibrate, calibrated, risk = check
    grid = report["grid"]
    n = train["epochs"] + 1
    if (
        len(grid) != n
        or forecasts.shape != (n, len(targets), 2, 8)
        or not np.isfinite(forecasts).all()
        or forecasts.dtype != np.float32
        or [row["epoch"] for row in grid] != list(range(n))
        or grid[0]["training"] is not None
        or any(not math.isfinite(i["training"]) for i in grid[1:])
        or len(report["permutations"]) != n - 1
        or len(set(report["permutations"])) != n - 1
    ):
        raise ValueError("Incomplete optimization record")
    checked = []
    for row, prediction in zip(grid, forecasts, strict=True):
        pair = tuple(x.astype(float) for x in prediction.swapaxes(0, 1))
        chosen = row["calibration"]
        verified = calibrate(*pair, targets, corpus)
        logits = calibrated(*pair, chosen)
        cost = risk(logits, targets, corpus)
        if (
            abs(cost - risk(calibrated(*pair, verified), targets, corpus)) > 2e-6
            or not math.isclose(cost, row["loss"], rel_tol=0, abs_tol=1e-8)
            or not np.allclose(
                logits, calibrated(*pair, verified), atol=0.002, rtol=0.002
            )
        ):
            raise ValueError("Calibration or validation loss mismatch")
        checked.append(cost)
    if abs(checked[0] - reference) > 2e-5 or report["selected"] != int(
        np.argmin(checked)
    ):
        raise ValueError("Wrong frozen parent or epoch")
    return grid[report["selected"]]


def complete(path, parent, mode, chosen, sha, settings):
    import torch

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    if digest(path) != sha:
        raise ValueError("Mismatched optimized weights")
    snap = torch.load(path, map_location="cpu", weights_only=True)
    allowed = set(settings["groups"][mode])
    expected = {
        k for k in parent["weights"] if mode == "all" or k.split(".")[0] in allowed
    }
    if (
        set(snap) != {"config", "weights", "calibration"}
        or snap["config"] != (parent["config"] | {"dropout": settings["dropout"]})
        or snap["calibration"] != chosen["calibration"]
        or set(snap["weights"]) != expected
    ):
        raise ValueError("Unexpected adapted checkpoint contents")
    for k, v in snap["weights"].items():
        source = parent["weights"][k]
        if (
            v.dtype != source.dtype
            or v.shape != source.shape
            or not v.isfinite().all()
            or (
                (chosen["epoch"] == 0 or k in {"center", "scale"})
                and not torch.equal(v, source)
            )
        ):
            raise ValueError("Invalid learned state")
    if mode == "readout":
        snap["weights"] = parent["weights"] | snap["weights"]
    model = StreamingAffect(EncoderConfig(**snap["config"]))
    model.load_state_dict(snap["weights"], strict=True)
    updated = sum(
        p.numel() for k, p in model.named_parameters() if k.split(".")[0] in allowed
    )
    return snap, updated


def replay(snap, outputs, selected):
    import torch

    from adaptive_s2s.affect_runtime import load_model
    from scripts.v6_adaptation_gpu import Examples
    from scripts.v6_transfer_data import DEV

    with np.load(DEV, allow_pickle=False) as z:
        data = Examples({k: z[k] for k in COLUMNS}, "cpu")
    model = load_model(snap)
    pieces = []
    with torch.inference_mode():
        for i in range(0, len(data.dev), 24):
            pair = model(*data.batch(data.dev[i : i + 24]))[:2]
            pieces.append(torch.stack(pair, dim=1).numpy())
    actual = np.concatenate(pieces)
    np.testing.assert_allclose(actual, outputs[selected], atol=0.002, rtol=0.0002)
    return float(np.max(np.abs(actual - outputs[selected])))


def locked_run(root, key, row, parent, mode, reference, targets, corpus, n_train):
    import torch
    from v6_evaluate import calibrate, calibrated

    from scripts.v6_transfer_fit import risk

    train = SPEC["train"]
    path = root / (key + ".npy")
    if (
        digest(path) != row["predictions"]
        or row["steps"] != math.ceil(n_train / train["batch_size"]) * train["epochs"]
    ):
        raise ValueError("Different forecast file or step count")
    outputs = np.load(path, allow_pickle=False)
    chosen = validate_grid(
        row, outputs, reference, train, (calibrate, calibrated, risk), targets, corpus
    )
    snap, updated = complete(
        root / (key + ".pt"), parent, mode, chosen, row["weights"], train
    )
    if row["updated_parameters"] != updated:
        raise ValueError("Changed optimization scope")
    drift = replay(snap, outputs, chosen["epoch"])
    directory = root / "release" / key
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "encoder.pt"
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / path.name
        torch.save(snap, staged)
        if not path.exists():
            path.hardlink_to(staged)
        if digest(path) != digest(staged):
            raise ValueError("Cannot replace an earlier checkpoint")
    print(key, chosen["epoch"], round(chosen["loss"], 6), flush=True)
    return row | {"deployed": digest(path), "replay_max_abs": drift}, outputs[0]


def freeze(job):
    import torch

    from scripts.v6_transfer_fit import targets

    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid job")
    torch.set_num_threads(1)
    root = ROOT / job
    with tempfile.TemporaryDirectory() as temp:
        _, expected = prepare(Path(temp), job)
    request, receipt = (root / "request.json", root / "receipt.json")
    results = json.loads(receipt.read_bytes())
    expected_keys = [f"{name}.{mode}.{seed}" for name, mode, seed in keys()]
    if (
        expected != json.loads(request.read_bytes())
        or results["request"] != digest(request)
        or results["job"] != job
        or list(results["runs"]) != expected_keys
    ):
        raise ValueError("Incomplete or changed remote trial")
    train, actor, listener, domain = targets()
    a, b = SPEC["train"]["label_weights"]
    votes = a * actor[~train] + b * listener[~train]
    locked, orders = {}, {}
    for name in SPEC["models"]:
        parent = torch.load(initial(name)[0], map_location="cpu", weights_only=True)
        original = None
        for arm, mode, seed in keys():
            if arm != name:
                continue
            key = f"{name}.{mode}.{seed}"
            selected, start = locked_run(
                root,
                key,
                results["runs"][key],
                parent,
                mode,
                expected["parents"][name]["loss"],
                votes,
                domain[~train],
                int(train.sum()),
            )
            if original is None:
                original = start
            if not np.allclose(original, start, rtol=1e-5, atol=1e-5):
                raise ValueError("Seeds or modes differ at initialization")
            if (
                orders.setdefault(seed, selected["permutations"])
                != selected["permutations"]
            ):
                raise ValueError("Unpaired minibatches")
            locked[key] = selected
        del parent
    write_once(
        LOCK,
        results
        | {
            "plan": digest(PLAN),
            "receipt": digest(receipt),
            "runs": locked,
            "parents": expected["parents"],
            "sources": expected["files"],
            "runner": digest(Path(__file__)),
            "counts": expected["counts"],
        },
    )


def launch(preview):
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        files, request = prepare(folder, job)
        target = folder / "run" if preview else ROOT / job
        cmd = remote.assemble(
            folder, target, "adapt", PROGRAM, files, request, timeout=9300
        )
        print("prepared", job, cmd.count("--upload"), flush=True)
        if not preview:
            if LOCK.exists():
                raise ValueError("Epoch selection is locked")
            remote.execute(cmd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    group.add_argument("--freeze")
    args = cli.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        launch(args.preview)
