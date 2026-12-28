import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_innovation as job
from scripts import v6_innovation_bank as bank
from scripts import v6_innovation_seal as seal
from scripts import v6_reference_fit as fit
from scripts import v6_reference_score as ref
from scripts import v6_reference_vectors as src
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as repository_sha
from scripts.v6_rav_ratings_data import committed

PLAN = job.PLAN.with_name("innovation_listener_plan.json")
ROOT = job.ROOT / "listener"
FIT = PLAN.with_name("innovation_listener_dev.json")
PRED = PLAN.with_name("innovation_listener_predictions.json")
OUT = PLAN.with_name("innovation_listener_test.json")
DEV = "development"


def sha(path):
    return repository_sha(path.resolve().relative_to(Path.cwd().resolve()))


def protocol():
    plan = committed(PLAN)
    if (
        tuple(plan["arms"]) != job.ARMS
        or plan["parent"] != job.design()["listener"]
        or plan["cases"] != ref.CONDITIONS
        or plan["parent"]["domains"] != ref.DOMAINS
        or plan["after"] != "innovation_test.json"
        or any(sha(Path(k)) != v for k, v in plan["files"].items())
    ):
        raise ValueError("Changed listener study or control")
    committed(PLAN.with_name(plan["after"]))
    seal.sealed()
    return plan


def checked(values, anchor):
    if (
        values.shape != (len(anchor), 1280)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
        or not np.array_equal(bank.subspace(values, "first"), anchor)
    ):
        raise ValueError("Listener anchor or pooled shape changed")
    return values


def path_for(arm, split):
    if arm not in job.ARMS or split not in (DEV, *ref.DOMAINS):
        raise ValueError("Unknown listener representation or split")
    return ROOT / split / (arm + ".npz")


def signature(arm, split):
    return {
        "arm": arm,
        "reference": src.signature(bank.SMALL, split),
        "plan": digest(PLAN),
        "sealed": digest(job.LOCK),
        "extractor": sha(Path(__file__)),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }


def prior_sha(split):
    if split == DEV:
        return committed(src.FIT)[bank.SMALL]["inputs"]["development"]
    return committed(ref.PRED)["arrays"][bank.SMALL][split]["vectors"]


@torch.inference_mode()
def extract(arm, split):
    if split == DEV:
        raw = src.development(True)
        frames = src.dequantize(raw.pop("frames"))
    else:
        raw = src.inputs.load(split, committed(src.inputs.LOCK))
        frames = raw["frames"]
    model = seal.load_encoder(arm)
    return src.reduce_bank(frames, raw["ticks"], lambda x: model.encode(x)[0])


def vectors(arm, split, build):
    path = path_for(arm, split)
    if split != DEV:
        if not FIT.exists():
            raise ValueError("Freeze all development heads before held selection")
        committed(FIT)
    meta = signature(arm, split)
    anchor = src.read(bank.SMALL, split, prior_sha(split))
    if build and not path.exists() and not path.with_suffix(".json").exists():
        if (FIT if split == DEV else PRED).exists():
            raise ValueError("Cannot regenerate a sealed representation")
        values = checked(extract(arm, split), anchor)
        save(path, meta, {"values": values})
    if not cached(path, meta):
        raise ValueError("Missing or changed representations")
    with np.load(path, allow_pickle=False) as z:
        return checked(z["values"], anchor)


def case(arm, seed, kind, stamp):
    if (
        arm not in job.ARMS
        or stamp["arm"] != arm
        or seed not in fit.CFG["seeds"]
        or kind not in fit.CFG["network"]
    ):
        raise ValueError("Unknown listener checkpoint")
    return ROOT / "heads" / f"{arm}.{kind}.{seed}.npz", dict(stamp, seed=seed, network=kind)


def training_stamp(arm):
    return signature(arm, DEV) | {"development": digest(path_for(arm, DEV))}


def calibrate(arm, build):
    if build and FIT.exists():
        raise ValueError("Development selection already frozen")
    values = vectors(arm, DEV, build)
    stamp = training_stamp(arm)
    raw = src.development()
    data = fit.prepare(values, raw)
    x = values[~raw["train"]]
    heads = {}
    for kind in fit.CFG["network"]:
        heads[kind] = []
        for seed in fit.CFG["seeds"]:
            path, meta = case(arm, seed, kind, stamp)
            if build and not path.exists() and not path.with_suffix(".json").exists():
                fit.learn(data, kind, seed, path, meta)
            trial = fit.restore(path, meta, kind)
            if not np.array_equal(data.mean, trial.mean) or not np.array_equal(data.std, trial.std):
                raise ValueError("Different train-only normalization")
            scores = torch.stack([fit.predict(trial, x, h) for h in data.history])
            if abs(fit.cost(scores, data.dev) - trial.stats["selected_ce"]) > 1e-6:
                raise ValueError("Changed development selection")
            heads[kind].append(trial.stats)
            if build:
                print(arm, kind, seed, trial.stats["epoch"], trial.stats["selected_ce"], flush=True)
    if stamp != training_stamp(arm):
        raise ValueError("Development inputs changed during fitting")
    return {"inputs": stamp, "heads": heads}


def all_heads():
    return {arm: calibrate(arm, False) for arm in job.ARMS}


def apply_heads(heads, x, part):
    relative = heads["relative"]
    n = len(part["self"])
    groups = {
        "baseline": [fit.predict(heads["current_only"], x)] * n,
        "self": [fit.predict(relative, x, h) for h in part["self"]],
        "foreign": [fit.predict(relative, x, h) for h in part["foreign"]],
        "empty": [fit.predict(relative, x)] * n,
        "repeated_current": [fit.predict(relative, x, stress=True)] * n,
    }
    logits = np.stack([torch.stack(groups[name]).numpy() for name in ref.CONDITIONS])
    ref.check_predictions(logits, part["self"])
    return logits


def predict(arm, x, part, selection):
    stamp = selection["inputs"]
    if training_stamp(arm) != stamp or len(x) != len(part["actors"]):
        raise ValueError("Misaligned prediction inputs")
    result = []
    for i, seed in enumerate(fit.CFG["seeds"]):
        heads = {}
        for kind in fit.CFG["network"]:
            path, meta = case(arm, seed, kind, stamp)
            trial = fit.restore(path, meta, kind)
            if trial.stats != selection["heads"][kind][i]:
                raise ValueError("Changed readout after selection")
            heads[kind] = trial
        result.append(apply_heads(heads, x, part))
    return np.stack(result)


def scores_path(arm, domain):
    return ROOT / "predictions" / f"{arm}.{domain}.npz"


def predictions(parts, build=False):
    if build and PRED.exists():
        raise ValueError("Already captured listener predictions")
    selected = committed(FIT)
    if selected != all_heads():
        raise ValueError("Changed listener development heads")
    basis = ref.inputs(parts)
    base = committed(ref.PRED)
    if any(v != base[k] for k, v in basis.items()):
        raise ValueError("Different corpora or speaker histories")
    stamp = basis | {"new_fit": digest(FIT), "prior": digest(ref.PRED)}
    table = {}
    for arm in job.ARMS:
        table[arm] = {}
        for d in ref.DOMAINS:
            x = vectors(arm, d, build)
            logits = predict(arm, x, parts[d], selected[arm])
            meta = dict(stamp, domain=d, arm=arm, vectors=digest(path_for(arm, d)))
            path = scores_path(arm, d)
            if build and not path.exists() and not path.with_suffix(".json").exists():
                save(path, meta, {"logits": logits})
            if not cached(path, meta):
                raise ValueError("Unverified listener prediction")
            with np.load(path, allow_pickle=False) as z:
                if logits.dtype != np.float32 or not np.array_equal(z["logits"], logits):
                    raise ValueError("Held replay differs")
            table[arm][d] = {
                "sha": digest(path),
                "vectors": meta["vectors"],
                "shape": list(logits.shape),
            }
    return stamp | {"arrays": table}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=[*job.ARMS, "freeze", "verify", "capture", "replay"])
    stage = cli.parse_args().stage
    torch.set_num_threads(1)
    protocol()
    if stage in job.ARMS:
        calibrate(stage, True)
    else:
        is_dev = stage in ("freeze", "verify")
        target = FIT if is_dev else PRED
        snapshot = (
            all_heads() if is_dev else predictions(src.prior.panel(False), stage == "capture")
        )
        if stage in ("freeze", "capture"):
            write_once(target, snapshot)
        elif committed(target) != snapshot:
            raise ValueError("Changed listener receipt")
        print(stage, digest(target))
