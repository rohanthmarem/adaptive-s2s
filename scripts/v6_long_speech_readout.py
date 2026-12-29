from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import speaker_views as sv
from adaptive_s2s.causal_prosody import AFFECT_LABELS
from scripts import run_v6_long_speech as remote
from scripts import v6_deep_voice_stream as deep
from scripts import v6_gated_stream as gated
from scripts import v6_long_speech_local as local
from scripts import v6_speaker_stream as old
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

data = local.data
ARMS = ("gated", "pair", "wide", "raw", "project", "small")
CLASSES = tuple(data.SOURCE["labels"])
PRIOR = data.PLAN["models"]["prior"]
WIDTHS = local.WIDTHS | dict.fromkeys(remote.gpu.NAMES, 2048)
HERE = Path("scripts/v6_long_speech_readout.py")
OUTPUT = data.ROOT / "outputs" / "scores.npz"


def layout(arm):
    if arm in ("wide", "small"):
        keys = old.views.PLAN["views"][arm]
    elif arm == "pair":
        keys = deep.fit.ARMS[arm]
    elif arm in ARMS:
        keys = gated.fit.ARMS[arm]
    else:
        raise ValueError("Unexpected listener")
    return tuple(keys)


def vectors(features, names, bases, power):
    if (
        len(names) != 5
        or set(names) != set(bases)
        or not set(names) <= features.keys()
        or not set(names) <= WIDTHS.keys()
        or power not in (0.0, 0.25)
    ):
        raise ValueError("Expected five fitted acoustic projections")
    n = len(features[names[0]])
    projected = {}
    for k in dict.fromkeys(names):
        matrix = features[k]
        if (
            n < 1
            or matrix.shape != (n, WIDTHS[k])
            or matrix.dtype != np.float32
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Mismatched acoustic moments")
        projected[k] = sv.project(bases[k], matrix, power)
    return np.concatenate([projected[key] for key in names], axis=1)


@torch.inference_mode()
def logits(x, heads):
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] < 1
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or len(heads) != 3
        or any(not 0.25 <= scale <= 3 for _, scale in heads)
    ):
        raise ValueError("Expected three calibrated readers")
    out = np.empty((len(x), 3, 8), np.float32)
    for r, vector in enumerate(x):
        turn = torch.from_numpy(vector)[None]
        for j, (head, temperature) in enumerate(heads):
            scores = head(turn, torch.zeros_like(turn))[0] * temperature
            if (
                scores.shape != (1, 8)
                or scores.dtype != torch.float32
                or not torch.isfinite(scores).all()
            ):
                raise ValueError("Invalid head scores")
            out[r, j] = scores[0].numpy()
    return out


def choose(values, labels=AFFECT_LABELS):
    if (
        len(set(labels)) != len(labels)
        or set(labels) != set(CLASSES) | {"calm"}
        or values.ndim != 3
        or values.shape[1:] != (3, 8)
        or not len(values)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError("Unexpected class or seed axis")
    active = values[:, :, [labels.index(k) for k in CLASSES]]
    return active.mean(axis=1).argmax(axis=1), active.argmax(axis=2)


def validate(values):
    if set(values) != set(ARMS) | {"prior"}:
        raise ValueError("Incomplete fitted listener ledger")
    for arm in ARMS:
        if len(values[arm]) != data.SIZE:
            raise ValueError("Incomplete prediction block")
        choose(values[arm])
    probs = values["prior"]
    if (
        probs.shape != (data.SIZE, len(CLASSES))
        or probs.dtype != np.float64
        or not np.isfinite(probs).all()
        or np.any(probs < 0)
        or not np.allclose(probs.sum(axis=1), 1)
    ):
        raise ValueError("Missing historical probabilities")


def restore(path, marker):
    if path.is_symlink() or path.with_suffix(".json").is_symlink():
        raise ValueError("Linked prediction archive")
    rows = local.legacy.bank.block(path, marker, False)
    validate(rows)
    return rows


def persist(path, marker, values):
    validate(values)
    if any(p.exists() or p.is_symlink() for p in (path, path.with_suffix(".json"))):
        raise ValueError("Retain preceding scores")
    save(path, marker, values)
    matched(restore(path, marker), values)


def matched(current, expected):
    validate(current)
    validate(expected)
    if any(not np.array_equal(current[k], v) for k, v in expected.items()):
        raise ValueError("Different predictions on replay")


def resolve(arm):
    names = layout(arm)
    if arm in ("gated", "project", "wide", "pair"):
        if arm == "wide":
            reader = old.reader(arm)
        elif arm == "pair":
            reader = deep.reader()
        else:
            reader = gated.reader(arm)
        bases = {k: reader.bases[alias] for k, alias in zip(names, reader.names, strict=True)}
        return bases, reader.power, reader.heads
    if arm == "raw":
        pool = gated.pool
        fit = gated.fit
        basis_dir = "pca"
        load = fit.readers
    elif arm == "small":
        pool = old.pool
        fit = old.views
        basis_dir = "basis"
        load = old.heads
    else:
        raise ValueError("Unknown comparison arm")
    record = committed(pool.FIT)
    meta = record["metadata"]
    if meta != fit.signature() | {"projection": meta["projection"]}:
        raise ValueError("Unrecognized acoustic fit")
    model = record["models"][arm]
    bases = {
        k: old.basis(pool.ROOT / basis_dir / f"{k}.npz", meta["projection"][k])
        for k in dict.fromkeys(names)
    }
    heads = load(arm, model, meta)
    for h, _ in heads:
        h.requires_grad_(False).eval()
    return bases, fit.CFG["exponents"][model["selected"]], heads


def baseline():
    previous = committed(data.DESIGN.with_name(data.SOURCE["prior"]))
    name = PRIOR.removesuffix("_live_full")
    if previous["primary"] != PRIOR or tuple(data.vab.SPEC["classes"]) != CLASSES:
        raise ValueError("Unexpected historical listener")
    records = data.files()
    files = {Path(r["rfilename"]).stem: r for r in records}
    rows = data.vab.recordings(name, files, previous["models"][name], previous["selection"])
    probs = []
    for _, path, tag in rows:
        if path.is_symlink():
            raise ValueError("Linked historical prediction")
        probs.append(data.vab.stored(path, tag))
    full = np.stack(probs)
    if hashlib.sha256(full.tobytes()).hexdigest() != previous["scores"][name]:
        raise ValueError("Changed historical predictions")
    return full[:, 0, 0, :].astype(np.float64)


def signature():
    data.protocol()
    deep.protocol()
    gated.fit.design()
    if (
        tuple(data.PLAN["models"]["arms"]) != ARMS
        or list(old.views.SEEDS) != list(gated.fit.SEEDS)
        or list(old.views.SEEDS) != list(deep.fit.SEEDS)
        or len(set(old.views.SEEDS)) != 3
        or torch.get_num_threads() != 1
        or data.PLAN["inference"]["omit"] != ["calm"]
        or deep.pool.FIT.name != data.PLAN["models"]["fit_dependency"].split("_after_")[0]
    ):
        raise ValueError("Incomplete long speech configuration")
    paths = (
        HERE,
        local.HERE,
        data.INPUTS,
        data.HIDDEN,
        data.LOCAL,
        old.pool.FIT,
        gated.pool.FIT,
        deep.pool.FIT,
        data.DESIGN,
        data.DESIGN.with_name(data.SOURCE["prior"]),
    )
    return {
        "files": {str(path): sha(path) for path in paths},
        "order": committed(data.INPUTS)["order"],
        "labels": list(AFFECT_LABELS),
        "classes": list(CLASSES),
        "prior": PRIOR,
        "arms": {k: list(layout(k)) for k in ARMS},
        "seeds": list(old.views.SEEDS),
        "clips": data.SIZE,
        "threads": 1,
    }


@torch.inference_mode()
def predict(stamp):
    current = local.frozen()
    stored = committed(data.HIDDEN)
    if (
        stored["order"] != stamp["order"]
        or stored["inputs"] != sha(data.INPUTS)
        or committed(data.LOCAL)["order"] != stamp["order"]
    ):
        raise ValueError("Long speech sources are out of order")
    packet = stored["remote"]
    hidden, _ = remote.files_for(packet["job"], packet)
    if set(current) & set(hidden) or set(current) | set(hidden) != set(WIDTHS):
        raise ValueError("Mismatched acoustic blocks")
    features = current | hidden
    result = {}
    for arm in ARMS:
        bases, power, heads = resolve(arm)
        vectors_for_arm = vectors(features, layout(arm), bases, power)
        result[arm] = logits(vectors_for_arm, heads)
    result["prior"] = baseline()
    validate(result)
    if stamp != signature():
        raise ValueError("Lineage changed during inference")
    return result


def receipt(marker):
    return marker | {"sha256": digest(OUTPUT), "metadata": digest(OUTPUT.with_suffix(".json"))}


def frozen():
    stamp = signature()
    stored = committed(data.PRED)
    if stored != receipt(stamp):
        raise ValueError("Changed prediction receipt")
    return restore(OUTPUT, stamp)


def run(mode):
    if mode == "verify":
        scores = frozen()
        matched(scores, predict(signature()))
        print("Verified", len(scores), data.SIZE)
        return
    if data.PRED.exists() or data.RESULT.exists():
        raise ValueError("Listener predictions are sealed")
    marker = signature()
    if mode == "capture":
        persist(OUTPUT, marker, predict(marker))
        print("Captured", data.SIZE)
    elif mode == "seal":
        scores = restore(OUTPUT, marker)
        matched(scores, predict(marker))
        write_once(data.PRED, receipt(marker))
        print("Reproduced and sealed", len(scores), data.SIZE)
    else:
        raise ValueError("Unknown mode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["capture", "seal", "verify"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.action)
