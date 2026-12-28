import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_chunk as job
from scripts import v6_chunk_features as bank
from scripts import v6_innovation_listener as previous
from scripts import v6_reference_fit as fit
from scripts import v6_reference_score as ref
from scripts import v6_reference_vectors as src
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


def protocol():
    cfg = job.design()["listener"]
    if (
        cfg["reference"] != previous.OUT.name
        or cfg["primary"] != "adapted_fused.self"
        or cfg["domains"] != list(bank.DOMAINS)
        or cfg["domains"] != ref.DOMAINS
        or previous.bank.SMALL != "guided_medium232"
        or cfg["controls"]
        != [
            "adapted.self",
            "converted_fused.self",
            "converted.self",
            "guided_medium232.self",
            "wide.self",
            "wide_delta.self",
        ]
    ):
        raise ValueError("Unexpected listener protocol")
    return cfg


def combine(arm, values, anchor):
    if arm not in bank.ARMS:
        raise ValueError("Unknown acoustic representation")
    bank.validate_vectors(values, len(values))
    if arm in bank.BRANCHES:
        if anchor is not None:
            raise ValueError("Unexpected companion features")
        return values
    if (
        anchor is None
        or anchor.shape != (len(values), 640)
        or anchor.dtype != np.float32
        or not np.isfinite(anchor).all()
    ):
        raise ValueError("Missing or incompatible deployed encoder")
    return np.concatenate((anchor, values), axis=1)


def stamp(arm, split):
    if arm not in bank.ARMS:
        raise ValueError("Unregistered branch")
    path = bank.branch_path(arm.removesuffix("_fused"), split)
    return {
        "arm": arm,
        "branch": digest(path),
        "evidence": digest(path.with_suffix(".json")),
        "anchor": None if arm in bank.BRANCHES else previous.prior_sha(split),
        "script": sha(Path("scripts/v6_chunk_listener.py")),
        "readout": sha(Path("scripts/v6_reference_fit.py")),
        "predictor": sha(Path("scripts/v6_innovation_listener.py")),
    }


def vectors(arm, split):
    signed = stamp(arm, split)
    values, device = bank.load_vectors(arm.removesuffix("_fused"), split)
    anchor = (
        None if signed["anchor"] is None else src.read(previous.bank.SMALL, split, signed["anchor"])
    )
    return combine(arm, values, anchor), device


def case(arm, seed, kind, meta):
    if (
        arm not in bank.ARMS
        or meta["arm"] != arm
        or seed not in fit.CFG["seeds"]
        or kind not in fit.CFG["network"]
    ):
        raise ValueError("Unregistered head")
    path = bank.ROOT / "heads" / f"{arm}.{kind}.{seed}.npz"
    return path, dict(meta, seed=seed, network=kind)


def calibrate(arm, build):
    bank.require_split(bank.DEV, build)
    key = stamp(arm, bank.DEV)
    values, device = vectors(arm, bank.DEV)
    raw = src.development()
    data = fit.prepare(values, raw)
    selected = values[~raw["train"]]
    heads = {kind: [] for kind in fit.CFG["network"]}
    for kind, rows in heads.items():
        for seed in fit.CFG["seeds"]:
            path, meta = case(arm, seed, kind, key)
            if build and not path.exists() and not path.with_suffix(".json").exists():
                fit.learn(data, kind, seed, path, meta)
            head = fit.restore(path, meta, kind)
            if not np.array_equal(data.mean, head.mean) or not np.array_equal(data.std, head.std):
                raise ValueError("Unexpected train-only statistics")
            scores = torch.stack([fit.predict(head, selected, h) for h in data.history])
            if abs(fit.cost(scores, data.dev) - head.stats["selected_ce"]) > 1e-6:
                raise ValueError("Development score changed after reload")
            rows.append({"file": digest(path), "metrics": head.stats})
            if build:
                print(arm, kind, seed, head.stats["epoch"], head.stats["selected_ce"], flush=True)
    if stamp(arm, bank.DEV) != key:
        raise ValueError("Development features changed")
    return {"inputs": key, "device": device, "cases": heads}


def all_heads():
    device = bank.compare_inputs(bank.DEV)
    heads = {arm: calibrate(arm, False) for arm in bank.ARMS}
    if any(entry["device"] != device for entry in heads.values()):
        raise ValueError("Different backends")
    return {"plan": sha(job.PLAN), "reference": sha(previous.OUT), "heads": heads, "device": device}


def predict(arm, split, parts, selected):
    locked = selected["heads"][arm]
    if stamp(arm, bank.DEV) != locked["inputs"]:
        raise ValueError("Changed training features")
    x, device = vectors(arm, split)
    if len(x) != len(parts["actors"]) or device != selected["device"]:
        raise ValueError("Mismatched corpus or device")
    trials = []
    for i, seed in enumerate(fit.CFG["seeds"]):
        heads = {}
        for kind in fit.CFG["network"]:
            path, meta = case(arm, seed, kind, locked["inputs"])
            entry = locked["cases"][kind][i]
            head = fit.restore(path, meta, kind)
            if digest(path) != entry["file"] or head.stats != entry["metrics"]:
                raise ValueError("Different head")
            heads[kind] = head
        trials.append(previous.apply_heads(heads, x, parts))
    return np.stack(trials)


def scores_path(arm, split):
    return bank.ROOT / "scores" / arm / (split + ".npz")


def predictions(parts, build=False):
    if build and bank.PRED.exists():
        raise ValueError("Sealed listener predictions")
    selected = committed(bank.FIT)
    if selected != all_heads():
        raise ValueError("Development record differs")
    basis = ref.inputs(parts)
    prior = committed(ref.PRED)
    if any(v != prior[k] for k, v in basis.items()):
        raise ValueError("Mismatched data or prior histories")
    proof = basis | {
        "new_fit": sha(bank.FIT),
        "previous": sha(previous.PRED),
        "reader": sha(Path("scripts/v6_chunk_listener.py")),
    }
    records = {a: {} for a in bank.ARMS}
    for d in bank.DOMAINS:
        if bank.compare_inputs(d) != selected["device"]:
            raise ValueError("Backend changed between development and evaluation")
        for arm in bank.ARMS:
            meta = proof | {"domain": d, "source": stamp(arm, d)}
            expected = predict(arm, d, parts[d], selected)
            path = scores_path(arm, d)
            fields = bank.block(path, meta, build)
            if fields is None:
                save(path, meta, {"logits": expected})
                fields = bank.block(path, meta, False)
            if (
                set(fields) != {"logits"}
                or fields["logits"].dtype != np.float32
                or not np.array_equal(fields["logits"], expected)
            ):
                raise ValueError("Changed prediction after reload")
            records[arm][d] = {
                "sha": digest(path),
                "shape": list(expected.shape),
                "inputs": meta["source"],
            }
    return proof | {"arrays": records}


def main(stage):
    protocol()
    if stage in bank.ARMS:
        calibrate(stage, True)
        return
    development = stage in ("freeze", "verify")
    path = bank.FIT if development else bank.PRED
    report = all_heads() if development else predictions(src.prior.panel(False), stage == "capture")
    if stage in ("freeze", "capture"):
        write_once(path, report)
    elif committed(path) != report:
        raise ValueError("Listener record differs")
    print(path, digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=[*bank.ARMS, "freeze", "verify", "capture", "replay"])
    torch.set_num_threads(1)
    main(cli.parse_args().stage)
