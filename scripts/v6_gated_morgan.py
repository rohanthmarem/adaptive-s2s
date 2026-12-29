from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_gated_views as fit
from scripts import v6_morgan_capture as legacy
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

pool = fit.pool
data = legacy.data
PLAN = pool.SPEC.with_name("wf_morgan_plan.json")
PRED = PLAN.with_name("wf_morgan_predictions.json")
RESULT = PLAN.with_name("wf_morgan_test.json")
ROOT = pool.ROOT / "morgan"
HERE = Path("scripts/v6_gated_morgan.py")


def protocol():
    p = committed(PLAN)
    if (
        p["arms"] != fit.ARMS
        or list(legacy.CONTROLS) != p["controls"]
        or p["prior_arms"] != list(legacy.model_names())
        or p["reference"] != "mv_wide"
        or p["primary"] != "gated"
        or p["fit_on_target"]
        or p["policy"]["remote_upload"]
        or any(p[k] != data.SPEC[k] for k in ("clip", "labels", "source"))
    ):
        raise ValueError("Transfer protocol differs")
    return p


def require(build):
    if (
        not pool.FIT.is_file()
        or set(committed(pool.FIT)["models"]) != set(fit.ARMS)
        or (build and PRED.exists())
    ):
        raise ValueError("All trained listeners must be frozen before a single capture")


def evidence(branch):
    if branch not in pool.TAPS:
        raise ValueError("Invalid speech branch")
    if torch.get_num_threads() != 1:
        raise ValueError("Use one CPU thread")
    proof = committed(pool.replay.CHECK)
    if (
        proof["fit"] != pool.sha(pool.job.FIT)
        or proof["replay"] != pool.sha(Path(pool.replay.__file__).resolve().relative_to(Path.cwd()))
        or any(proof["max_errors"]["future"] + proof["max_errors"]["reset"])
    ):
        raise ValueError("Missing validated encoder")
    return {
        "branch": branch,
        "fit": pool.sha(pool.FIT),
        "weights": pool.sha(pool.job.FIT),
        "verification": pool.sha(pool.replay.CHECK),
        "implementation": fit.signature(),
    }


def identity(branch):
    return evidence(branch) | {
        "study": pool.sha(PLAN),
        "runner": pool.sha(HERE),
        "manifest": pool.sha(data.MANIFEST),
        "source": pool.sha(data.PRED),
        "baseline": pool.sha(data.RESULT),
    }


@torch.inference_mode()
def branch(name, table, manifest, build, deadline):
    if name not in pool.TAPS or (build and deadline is None):
        raise ValueError("Invalid feature request")
    require(build)
    inputs = identity(name)
    positions = list(table.values())
    model = None
    packets = []
    hashes = []
    for j, row in enumerate(manifest["blocks"]):
        path = ROOT / "features" / name / f"{j:03d}.npz"
        stamp = inputs | {"source": row, "block": j}
        values = pool.audio.block(path, stamp, build)
        if values is None:
            if time.monotonic() >= deadline:
                print("paused", name, j, flush=True)
                return None
            waves, ticks, sha = data.block(positions, manifest["inputs"], j, False)
            if sha != row["sha"] or int(ticks.sum()) != row["ticks"] or len(waves) != row["n"]:
                raise ValueError("Mismatched Morgan recordings")
            if model is None:
                model = pool.model_for(name)
            stem, context = model
            frames = pool.audio.convolve(waves, ticks, stem, "cpu", pool.LIMITS["batch"])
            computed = pool.encode(context, frames, ticks, name)
            pool.validate(computed, name, row["n"])
            save(path, stamp, computed)
            values = pool.audio.block(path, stamp, False)
            if any(not np.array_equal(v, values[k]) for k, v in computed.items()):
                raise ValueError("Different features after reload")
            print(name, j + 1, len(manifest["blocks"]), flush=True)
        pool.validate(values, name, row["n"])
        packets.append(values)
        hashes.append(digest(path))
    combined = {k: np.concatenate([x[k] for x in packets]) for k in packets[0]}
    pool.validate(combined, name, len(table))
    if identity(name) != inputs:
        raise ValueError("Speech feature source changed")
    return combined, hashes


def join(original, speech, n):
    if not set(pool.ORIGINAL).issubset(original) or set(speech) != set(pool.TAPS):
        raise ValueError("Missing transfer branches")
    result = {k: original[k] for k in pool.ORIGINAL}
    for key, values in speech.items():
        pool.validate(values, key, n)
        result.update(values)
    if set(result) != set(pool.WIDTHS) or any(
        x.shape != (n, pool.WIDTHS[k]) or x.dtype != np.float32 or not np.isfinite(x).all()
        for k, x in result.items()
    ):
        raise ValueError("Invalid transfer geometry")
    return result


def path_for(arm):
    if arm not in fit.ARMS:
        raise ValueError("Unknown transfer model")
    return ROOT / "predictions" / f"{arm}.npz"


def read(arm, stamp, expected=None):
    path = path_for(arm)
    if path.is_symlink() or (expected is not None and digest(path) != expected):
        raise ValueError("Changed predictions")
    values = pool.audio.block(path, stamp | {"model": arm}, False)
    if set(values) != {"logits"}:
        raise ValueError("Unregistered output arrays")
    return legacy.arrange(values["logits"], legacy.CONTROLS, data.N)


def write(arm, stamp, logits, build):
    path = path_for(arm)
    legacy.arrange(logits, legacy.CONTROLS, data.N)
    if build and not path.exists() and not path.with_suffix(".json").exists():
        save(path, stamp | {"model": arm}, {"logits": logits})
    if not np.array_equal(read(arm, stamp), logits):
        raise ValueError("Different transfer results on replay")
    return digest(path)


@torch.inference_mode()
def trials(arrays, part):
    fit.design()
    trained = committed(pool.FIT)
    meta = trained["metadata"]
    if meta != fit.signature() | {"projection": meta["projection"]} or set(
        meta["projection"]
    ) != set(pool.WIDTHS):
        raise ValueError("Mismatched WavLM training features")
    bases = {
        k: legacy.stream.basis(pool.ROOT / "pca" / f"{k}.npz", v)
        for k, v in meta["projection"].items()
    }
    projected = fit.pca.transform(arrays, bases)
    for name in fit.ARMS:
        z = fit.predict(name, projected, part, trained["models"][name], meta)
        yield name, legacy.arrange(z, fit.CFG["names"], len(part["actors"]))


def predict(build):
    require(build)
    protocol()
    table, frozen, base = legacy.seal_inputs()
    previous, part, stamp = legacy.features()
    if stamp != committed(data.PRED)["inputs"] or legacy.stamp_without_blocks(stamp) != base:
        raise ValueError("Changed earlier speaker features")
    values = {}
    hashes = {}
    parents = {k: identity(k) for k in pool.TAPS}
    for k in pool.TAPS:
        values[k], hashes[k] = branch(k, table, frozen, False, None)
    merged = join(previous, values, data.N)
    inputs = {"dependencies": parents, "blocks": hashes, "prior": stamp}
    records = {arm: write(arm, inputs, x, build) for arm, x in trials(merged, part)}
    if set(records) != set(fit.ARMS) or parents != {k: identity(k) for k in pool.TAPS}:
        raise ValueError("Incomplete transfer or changed dependencies")
    return {"inputs": inputs, "arrays": records, "shape": [3, len(legacy.CONTROLS), 8, data.N, 8]}


def main(command, seconds):
    if command in pool.TAPS:
        if not seconds or seconds < 1:
            raise ValueError("Expected positive time limit")
        require(True)
        protocol()
        table, manifest, _ = legacy.seal_inputs()
        result = branch(command, table, manifest, True, time.monotonic() + seconds)
        if result is not None:
            print("complete", command, len(result[1]), len(table))
        return
    if command == "capture":
        write_once(PRED, predict(True))
    elif command != "verify" or predict(False) != committed(PRED):
        raise ValueError("Transfer replay differs")
    print(command, digest(PRED))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=[*pool.TAPS, "capture", "verify"])
    cli.add_argument("--seconds", type=int)
    args = cli.parse_args()
    torch.set_num_threads(1)
    main(args.command, args.seconds)
