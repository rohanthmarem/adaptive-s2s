from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from adaptive_s2s import conditional_labels as head
from scripts import v6_morgan_capture as morgan
from scripts import v6_speaker_views as fit
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

pool = fit.pool
bank = fit.bank
ref = fit.ref
CFG = fit.CFG
SPEC = pool.SPEC.with_name("conditional_plan.json")
PLAN = json.loads(SPEC.read_bytes())
FIT = SPEC.with_name("conditional_fit.json")
PRED = SPEC.with_name("conditional_predictions.json")
OUT = SPEC.with_name("conditional_test.json")
ROOT = pool.ROOT.parent / "conditional"
ARMS = PLAN["arms"]


def design():
    pool.protocol()
    if (
        committed(SPEC) != PLAN
        or PLAN["labels"] != list(morgan.AFFECT_LABELS)
        or PLAN["prediction"]["controls"] != CFG["names"]
        or PLAN["prediction"]["training_seeds"] != list(fit.SEEDS)
        or set(PLAN["prediction"]["joint_panels"]) != set(bank.DOMAINS) | {"morgan"}
        or set(ARMS) != {"wide", "small", "continued", "speech", "calm", "surprise", "marginal"}
        or any(
            view not in fit.PLAN["views"] or mode not in head.MODES for view, mode in ARMS.values()
        )
        or set(PLAN["frozen"])
        != {
            p.name
            for p in (
                pool.SPEC,
                pool.INPUTS,
                pool.FIT,
                pool.PRED,
                pool.OUT,
                morgan.data.PLAN,
                morgan.data.MANIFEST,
                morgan.data.PRED,
                morgan.data.RESULT,
                SPEC.with_name("morgan_errors.json"),
                SPEC.with_name("listener_reference_plan.json"),
                SPEC.with_name("listener_reference_dev.json"),
            )
        }
    ):
        raise ValueError("Unrecognized conditional label protocol")
    for file, sha in PLAN["frozen"].items():
        if digest(SPEC.with_name(file)) != sha:
            raise ValueError("Changed source receipt")
    return {
        "plan": pool.sha(SPEC),
        "prior": pool.sha(pool.FIT),
        "source": {
            p.name: digest(p) for p in (Path(__file__), Path(head.__file__), Path(morgan.__file__))
        },
    }


def model_for(arm, cfg):
    _, mode = ARMS[arm]
    return head.ConditionalViews(
        cfg["rank"],
        cfg["hidden"],
        cfg["fusion"],
        cfg["dropout"],
        cfg["whole_view_dropout"],
        mode=mode,
    )


def case(arm, index, seed, stamp):
    if arm not in ARMS or index not in range(len(CFG["exponents"])) or seed not in fit.SEEDS:
        raise ValueError("Unknown training run")
    view, mode = ARMS[arm]
    return ROOT / "heads" / f"{arm}.{index}.{seed}.npz", stamp | {
        "arm": arm,
        "view": view,
        "mode": mode,
        "power": CFG["exponents"][index],
        "seed": seed,
    }


def restore(path, meta, cfg=CFG):
    base, stats = fit.restore(path, meta, cfg)
    model = model_for(meta["arm"], cfg)
    model.load_state_dict(base.state_dict(), strict=True)
    return model.eval().requires_grad_(False), stats


def learn(data, path, meta, cfg=CFG):
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Checkpoint already exists")
    seed = meta["seed"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr, dev = data.train, data.dev
    model = model_for(meta["arm"], cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    refs = fit.references(data)
    losses = []
    for epoch in range(cfg["epochs"]):
        history = ref.schedules(tr.codes.numpy(), tr.actor, [seed + epoch * 100003])[0]
        recent = ref.augment(tr.x, history, rng.random(len(tr.x)))
        model.train()
        for idx in torch.from_numpy(rng.permutation(len(tr.x))).split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            joint, views = model(tr.x[idx], recent[idx])
            loss = head.objective(joint, views, tr.target[idx], tr.codes[idx], cfg["auxiliary"])
            (tr.weights[idx] * len(tr.x) * loss).mean().backward()
            optimizer.step()
        predictions = fit.validation(model, dev.x, refs)
        value = ref.cost(predictions, dev)
        if not np.isfinite(value):
            raise ValueError("Nonfinite validation loss")
        if not losses or value < min(losses):
            state = {
                name: p.detach().cpu().numpy().copy() for name, p in model.state_dict().items()
            }
            best = predictions
        losses.append(value)
    temperature, cost = ref.scale(best, dev)
    save(
        path,
        meta,
        state
        | {
            "trace": np.array(losses),
            "inverse_temperature": np.array(temperature),
            "score": np.array(cost),
        },
    )


def fit_arm(arm, projected, raw, stamp, build, cfg=CFG):
    view = ARMS[arm][0]
    groups = []
    for index, embeddings in enumerate(projected):
        data = fit.prepare(fit.concatenate(embeddings, view, cfg["rank"]), raw)
        runs = []
        for seed in fit.SEEDS:
            path, meta = case(arm, index, seed, stamp)
            if build and not path.exists() and not path.with_suffix(".json").exists():
                start = perf_counter()
                learn(data, path, meta, cfg)
                print(arm, index, seed, round(perf_counter() - start, 2), flush=True)
            model, stats = restore(path, meta, cfg)
            fit.audit(model, data, stats)
            runs.append(stats | {"seed": seed, "file": digest(path)})
        groups.append(runs)
    return {"cases": groups, "selected": fit.select(groups)}


def training(arm=None):
    if arm is not None and (FIT.exists() or arm not in ARMS):
        raise ValueError("Training is closed or not planned")
    stamp = design()
    source = committed(pool.FIT)["metadata"]
    views = pool.development()
    raw = fit.src.development()
    bases, hashes = fit.projections(views, raw["train"], fit.signature(), False)
    if source != fit.signature() | {"projection": hashes}:
        raise ValueError("Unverified projection or training features")
    stamp = stamp | {"base": source}
    projected = [fit.transform(views, bases, p) for p in CFG["exponents"]]
    del views
    if arm is not None:
        record = fit_arm(arm, projected, raw, stamp, True)
        print(arm, "selected", record["selected"], flush=True)
        return
    return {
        "metadata": stamp,
        "models": {name: fit_arm(name, projected, raw, stamp, False) for name in ARMS},
    }, bases


def predict(arm, projected, part, result, stamp, cfg=CFG):
    index = fit.select(result["cases"])
    if index != result["selected"]:
        raise ValueError("Changed development choice")
    x = torch.from_numpy(fit.concatenate(projected, ARMS[arm][0], cfg["rank"]))
    trials = []
    for row in result["cases"][index]:
        path, meta = case(arm, index, row["seed"], stamp)
        model, stats = restore(path, meta, cfg)
        if row != stats | {"seed": meta["seed"], "file": digest(path)}:
            raise ValueError("Changed conditional head")
        values = fit.estimate(model, x, part, stats["inverse_temperature"])
        trials.append(np.stack([values[name] for name in cfg["names"]]))
    return np.stack(trials)


def path_for(arm, domain):
    if arm not in ARMS or domain not in PLAN["prediction"]["joint_panels"]:
        raise ValueError("Unknown prediction arm or panel")
    return ROOT / "predictions" / f"{arm}.{domain}.npz"


def panels(parts):
    prior = committed(pool.PRED)
    basis = pool.study.ref.inputs(parts)
    if set(parts) != set(bank.DOMAINS) or any(v != prior[k] for k, v in basis.items()):
        raise ValueError("Listener population changed")
    for domain in bank.DOMAINS:
        inputs, source = pool.sources(domain)
        if source != prior["sources"][domain] or source["rows"] != len(parts[domain]["actors"]):
            raise ValueError("Changed fixed listener features")
        yield domain, inputs, parts[domain], source
    transfer, schedule, identity = morgan.features()
    if identity != committed(morgan.data.PRED)["inputs"]:
        raise ValueError("Changed Morgan prediction order")
    yield "morgan", transfer, schedule, identity


def packet(path, meta, expected, build):
    record = bank.block(path, meta, build)
    if record is None:
        save(path, meta, {"logits": expected})
        record = bank.block(path, meta, False)
    if (
        set(record) != {"logits"}
        or record["logits"].dtype != np.float32
        or not np.isfinite(expected).all()
        or not np.array_equal(record["logits"], expected)
    ):
        raise ValueError("Changed predictions or missing controls")
    return {"sha": digest(path), "shape": list(expected.shape)}


def predictions(parts, build=False):
    if build and PRED.exists():
        raise ValueError("Predictions already sealed")
    record, bases = training()
    if committed(FIT) != record:
        raise ValueError("Different development checkpoints")
    context = {
        "development": pool.sha(FIT),
        "previous": pool.sha(pool.PRED),
        "transfer": pool.sha(morgan.data.PRED),
        "plan": pool.sha(SPEC),
    }
    sources = {}
    arrays = {arm: {} for arm in ARMS}
    for domain, inputs, part, source in panels(parts):
        sources[domain] = source
        for index, exponent in enumerate(CFG["exponents"]):
            arms = [k for k in ARMS if record["models"][k]["selected"] == index]
            if not arms:
                continue
            projected = fit.transform(inputs, bases, exponent)
            for arm in arms:
                expected = predict(arm, projected, part, record["models"][arm], record["metadata"])
                if expected.shape != (3, 4, *part["self"].shape[:2], 8):
                    raise ValueError("Incomplete conditional trajectories")
                meta = context | {"arm": arm, "domain": domain, "source": source}
                arrays[arm][domain] = packet(path_for(arm, domain), meta, expected, build)
            del projected
    if any(set(v) != set(PLAN["prediction"]["joint_panels"]) for v in arrays.values()):
        raise ValueError("Missing evaluation panel")
    return context | {"arrays": arrays, "sources": sources}


def main(command):
    if command in ARMS:
        training(command)
        return
    development = command in ("freeze", "verify")
    path = FIT if development else PRED
    report = (
        training()[0]
        if development
        else predictions(fit.src.prior.panel(False), command == "capture")
    )
    if command in ("freeze", "capture"):
        write_once(path, report)
    elif report != committed(path):
        raise ValueError("Reproduction failed")
    print(path, digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=(*ARMS, "freeze", "verify", "capture", "replay"))
    torch.set_num_threads(1)
    main(cli.parse_args().command)
