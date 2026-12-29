from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_long_speech_readout as readout
from scripts import v6_mandarin_speech as study
from scripts import v6_morgan_score as checks
from scripts import v6_persian as history
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

HERE = Path("scripts/v6_mandarin_readout.py")
ROOT = study.ROOT / "predictions"
CFG = study.SPEC["predictions"]
CONTROLS = study.legacy.CONTROLS


def schedule(names, complete=True):
    expected = study.SPEC["dataset"]["actor"]
    ids = np.asarray([study.data.parse(k).actor - 1 for k in names], np.int32)
    if (
        len(names) != len(set(names))
        or not np.array_equal(np.unique(ids), np.arange(len(expected)))
        or complete
        and np.bincount(ids).tolist() != expected
    ):
        raise ValueError("Not a registered speaker population")
    return history.timeline(ids)


def audit(x, part):
    if part["rounds"].shape != (8, len(part["actors"])):
        raise ValueError("Missing enrollment orders")
    study.legacy.arrange(x, CONTROLS, len(part["actors"]))
    checks.audit(x, part)


@torch.inference_mode()
def trials(matrix, part, heads):
    if (
        len(heads) != 3
        or matrix.ndim != 2
        or len(matrix) != len(part["actors"])
        or matrix.dtype != np.float32
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Unmatched acoustic features or listener seeds")
    x = torch.from_numpy(matrix)
    result = []
    for net, temperature in heads:
        values = study.legacy.views.estimate(net, x, part, temperature)
        result.append(np.stack([values[k] for k in CONTROLS]))
    scores = np.stack(result)
    audit(scores, part)
    return scores


def load(path, meta, part, witness):
    if (
        path.is_symlink()
        or path.with_suffix(".json").is_symlink()
        or path.parent.is_symlink()
        or not cached(path, meta)
        or digest(path) != witness
    ):
        raise ValueError("Unverified listener outputs")
    with np.load(path, allow_pickle=False) as f:
        if f.files != ["logits"]:
            raise ValueError("Wrong prediction record")
        scores = f["logits"]
    audit(scores, part)
    return scores


def record(path, meta, scores, part, build):
    audit(scores, part)
    if build:
        side = path.with_suffix(".json")
        if path.parent.is_symlink() or any(p.exists() or p.is_symlink() for p in (path, side)):
            raise ValueError("Predictions already stored")
        save(path, meta, {"logits": scores})
    witness = digest(path)
    observed = load(path, meta, part, witness)
    if not np.array_equal(scores, observed):
        raise ValueError("Changed listener logits")
    return witness


def marker():
    study.metadata()
    readout.deep.protocol()
    readout.gated.fit.design()
    seeds = list(readout.old.views.SEEDS)
    if (
        CFG["arms"] != list(readout.ARMS)
        or CFG["layout"] != {k: list(readout.layout(k)) for k in readout.ARMS}
        or tuple(CFG["controls"]) != CONTROLS
        or CFG["shape"] != [3, 4, 8, study.data.PUB["validated"], 8]
        or history.SPEC["history"] != CFG["history"]
        or len(set(seeds)) != 3
        or seeds != list(readout.gated.fit.SEEDS)
        or seeds != list(readout.deep.fit.SEEDS)
    ):
        raise ValueError("Changed transfer configuration")
    source = (
        HERE,
        study.FEATURES,
        study.PLAN,
        readout.old.pool.FIT,
        readout.gated.pool.FIT,
        readout.deep.pool.FIT,
    )
    return {
        "seeds": seeds,
        "files": {str(p): sha(p) for p in source},
        "labels": list(readout.AFFECT_LABELS),
        "layout": CFG["layout"],
    }


def output(arm):
    if arm not in readout.ARMS:
        raise ValueError("Unregistered listener")
    return ROOT / (arm + ".npz")


@torch.inference_mode()
def capture(build):
    if build and (study.PRED.exists() or study.RESULT.exists()):
        raise ValueError("Scores already frozen")
    stamp = marker()
    features, proof = study.collect("all", 300, merge=True)
    if proof != committed(study.FEATURES) or set(features) != set(readout.WIDTHS):
        raise ValueError("Changed speech features")
    part = schedule(study.data.manifest()[0])
    records = {}
    for arm in readout.ARMS:
        bases, power, heads = readout.resolve(arm)
        vectors = readout.vectors(features, readout.layout(arm), bases, power)
        scores = trials(vectors, part, heads)
        records[arm] = record(output(arm), stamp | {"arm": arm}, scores, part, build)
        print("verified", arm, list(scores.shape), flush=True)
        del vectors, scores
    if stamp != marker():
        raise ValueError("Changed fit during inference")
    return {"inputs": stamp, "outputs": records, "shape": CFG["shape"]}


def frozen():
    receipt = committed(study.PRED)
    if (
        receipt["inputs"] != marker()
        or receipt["shape"] != CFG["shape"]
        or set(receipt["outputs"]) != set(readout.ARMS)
    ):
        raise ValueError("Missing frozen predictions")
    names, _ = study.data.manifest()
    p = schedule(names)
    for arm in readout.ARMS:
        yield arm, load(output(arm), receipt["inputs"] | {"arm": arm}, p, receipt["outputs"][arm])


def run(verify):
    prediction = capture(not verify)
    if verify:
        if prediction != committed(study.PRED):
            raise ValueError("Changed listener replay")
    else:
        write_once(study.PRED, prediction)
    print(prediction["shape"], digest(study.PRED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    run(parser.parse_args().verify)
