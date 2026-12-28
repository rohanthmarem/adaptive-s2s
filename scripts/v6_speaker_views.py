from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from adaptive_s2s import speaker_views as sv
from scripts import v6_context_pool as pool
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

bank = pool.bank
ref = pool.study.fit
src = bank.src
PLAN = pool.PLAN
CFG = PLAN["training"]
SEEDS = ref.CFG["seeds"]


def concatenate(views, arm, rank):
    if arm not in PLAN["views"] or set(views) != set(PLAN["widths"]):
        raise ValueError("Unknown set of speech features")
    rows = len(views["small"])
    if not rows or any(
        v.shape != (rows, rank) or v.dtype != np.float32 or not np.isfinite(v).all()
        for v in views.values()
    ):
        raise ValueError("Mismatched speech representations")
    return np.concatenate([views[k] for k in PLAN["views"][arm]], axis=1)


def prepare(joined, raw):
    if joined.ndim != 2 or joined.dtype != np.float32 or not np.isfinite(joined).all():
        raise ValueError("Invalid projected features")
    data = ref.prepare(joined, raw)
    train = raw["train"]
    return replace(
        data,
        train=replace(data.train, x=torch.from_numpy(joined[train])),
        dev=replace(data.dev, x=torch.from_numpy(joined[~train])),
        mean=np.zeros(joined.shape[1], np.float32),
        std=np.ones(joined.shape[1], np.float32),
    )


def network(cfg):
    return sv.SpeakerViews(
        cfg["rank"], cfg["hidden"], cfg["fusion"], cfg["dropout"], cfg["whole_view_dropout"]
    )


def risk(joint, individual, target, codes, weight):
    n = sv.SpeakerViews.count
    if individual.shape != (len(joint), n, 8):
        raise ValueError("Missing individual view")
    per_view = ref.row_loss(
        individual.flatten(0, 1), target.repeat_interleave(n, 0), codes.repeat_interleave(n)
    ).reshape(-1, n)
    return ref.row_loss(joint, target, codes) + weight * per_view.mean(1)


def references(data):
    return [torch.from_numpy(ref.features.reference(data.dev.x.numpy(), h)) for h in data.history]


@torch.inference_mode()
def validation(model, x, refs):
    model.eval()
    return torch.stack([model(x, h)[0] for h in refs])


def learn(data, seed, path, meta, cfg=CFG):
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Checkpoint already exists")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr, dev = data.train, data.dev
    model = network(cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    prior = references(data)
    losses = []
    for epoch in range(cfg["epochs"]):
        history = ref.schedules(tr.codes.numpy(), tr.actor, [seed + epoch * 100003])[0]
        recent = ref.augment(tr.x, history, rng.random(len(tr.x)))
        order = torch.from_numpy(rng.permutation(len(tr.x)))
        model.train()
        for idx in order.split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            output, views = model(tr.x[idx], recent[idx])
            loss = risk(output, views, tr.target[idx], tr.codes[idx], cfg["auxiliary"])
            (tr.weights[idx] * len(tr.x) * loss).mean().backward()
            optimizer.step()
        predictions = validation(model, dev.x, prior)
        value = ref.cost(predictions, dev)
        if not np.isfinite(value):
            raise ValueError("Nonfinite development loss")
        if not losses or value < min(losses):
            state = {k: p.detach().cpu().numpy().copy() for k, p in model.state_dict().items()}
            selected = predictions
        losses.append(value)
    scale, ce = ref.scale(selected, dev)
    save(
        path,
        meta,
        state
        | {
            "trace": np.array(losses),
            "inverse_temperature": np.array(scale),
            "score": np.array(ce),
        },
    )


def restore(path, meta, cfg=CFG):
    data = bank.block(path, meta, False)
    model = network(cfg)
    state = model.state_dict()
    if set(data) != set(state) | {"score", "trace", "inverse_temperature"} or any(
        v.dtype.kind != "f" or not np.isfinite(v).all() for v in data.values()
    ):
        raise ValueError("Invalid checkpoint contents")
    if any(data[k].shape != v.shape or data[k].dtype != np.float32 for k, v in state.items()):
        raise ValueError("Mismatched view network")
    trace = data["trace"]
    if (
        trace.shape != (cfg["epochs"],)
        or data["score"].shape
        or data["inverse_temperature"].shape
        or not 0 < data["score"] <= trace.min()
        or not 0.25 <= data["inverse_temperature"] <= 3
    ):
        raise ValueError("Inconsistent development selection")
    model.load_state_dict({k: torch.from_numpy(data[k]) for k in state}, strict=True)
    stats = {
        "epoch": int(np.argmin(trace)) + 1,
        "trace": trace.tolist(),
        "score": float(data["score"]),
        "inverse_temperature": float(data["inverse_temperature"]),
    }
    return model.eval().requires_grad_(False), stats


def audit(model, data, stats):
    output = validation(model, data.dev.x, references(data))
    temperature, score = ref.scale(output, data.dev)
    if (
        stats["epoch"] != np.argmin(stats["trace"]) + 1
        or min(stats["trace"]) != ref.cost(output, data.dev)
        or stats["score"] != score
        or stats["inverse_temperature"] != temperature
    ):
        raise ValueError("Development replay mismatch")


def select(results):
    if len(results) != len(CFG["exponents"]) or any(
        [case["seed"] for case in group] != list(SEEDS) for group in results
    ):
        raise ValueError("Incomplete paired seeds")
    scores = np.array([[r["score"] for r in cases] for cases in results])
    if not np.isfinite(scores).all() or (scores <= 0).any():
        raise ValueError("Invalid validation score")
    return int(np.argmin(scores.mean(1)))


@torch.inference_mode()
def estimate(model, x, part, alpha):
    own, other = part["self"], part["foreign"]
    if (
        model.training
        or own.ndim != 3
        or not len(own)
        or own.shape[1:] != (len(x), ref.HISTORY)
        or own.shape != other.shape
        or not np.array_equal(own < 0, other < 0)
        or not 0.25 <= alpha <= 3
    ):
        raise ValueError("Unmatched listener histories")
    for h in (own, other):
        if h.dtype.kind != "i" or h.min() < -1 or h.max() >= len(x):
            raise ValueError("History outside speaker panel")

    def scaled(history):
        return (model(x, history)[0] * alpha).numpy()

    def relative(draws):
        return np.stack(
            [scaled(torch.from_numpy(ref.features.reference(x.numpy(), h))) for h in draws]
        )

    def fixed(reference):
        return np.repeat(scaled(reference)[None], len(own), axis=0)

    values = {
        "self": relative(own),
        "foreign": relative(other),
        "empty": fixed(torch.zeros_like(x)),
        "repeated_current": fixed(x * (ref.HISTORY / (ref.HISTORY + 2))),
    }
    start = (own < 0).all(-1)
    if any(
        not np.array_equal(values[k][start], values["empty"][start]) for k in ("self", "foreign")
    ):
        raise ValueError("Past speech used at turn zero")
    return values


def signature():
    files = [
        Path(p)
        for p in (
            __file__,
            pool.__file__,
            sv.__file__,
            ref.__file__,
            src.__file__,
            ref.features.__file__,
        )
    ]
    return {
        "plan": pool.sha(pool.SPEC),
        "inputs": pool.sha(pool.INPUTS),
        "source": pool.sha(src.LOCK),
        "reader": {p.name: pool.sha(p) for p in files},
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }


def projections(views, train, stamp, build, cfg=CFG):
    bases, records = {}, {}
    for name, rows in views.items():
        path = pool.ROOT / "basis" / f"{name}.npz"
        meta = stamp | {
            "input": name,
            "rank": cfg["rank"],
            "mask": src.array_hash(train),
            "data": src.array_hash(rows[train]),
        }
        fields = bank.block(path, meta, build)
        if fields is None:
            save(path, meta, sv.fit_projection(rows, train, cfg["rank"])._asdict())
            fields = bank.block(path, meta, False)
        if set(fields) != set(sv.Projection._fields):
            raise ValueError("Incorrect stored projection")
        basis = sv.Projection(**fields)
        if len(basis.variance) != cfg["rank"]:
            raise ValueError("Unexpected fitted rank")
        bases[name] = basis
        records[name] = digest(path)
    return bases, records


def transform(views, bases, power):
    if set(views) != set(bases):
        raise ValueError("Missing projection data")
    return {name: sv.project(bases[name], rows, power) for name, rows in views.items()}


def case(arm, idx, seed, meta):
    if arm not in PLAN["views"] or idx not in range(len(CFG["exponents"])) or seed not in SEEDS:
        raise ValueError("Unexpected training case")
    path = pool.ROOT / "heads" / f"{arm}.{idx}.{seed}.npz"
    return path, meta | {"arm": arm, "power": CFG["exponents"][idx], "seed": seed}


def calibrate(arm, projected, raw, meta, build, cfg=CFG):
    groups = []
    for index, views in enumerate(projected):
        data = prepare(concatenate(views, arm, cfg["rank"]), raw)
        cases = []
        for seed in SEEDS:
            path, details = case(arm, index, seed, meta)
            if build and not path.exists() and not path.with_suffix(".json").exists():
                start = perf_counter()
                learn(data, seed, path, details, cfg)
                print(arm, index, seed, "fit", round(perf_counter() - start, 2), flush=True)
            model, stats = restore(path, details, cfg)
            audit(model, data, stats)
            cases.append(stats | {"seed": seed, "file": digest(path)})
        groups.append(cases)
        if build:
            print(arm, index, [round(k["score"], 6) for k in cases], flush=True)
    return {"cases": groups, "selected": select(groups)}


def training(arm=None):
    if arm is not None and (pool.FIT.exists() or arm not in PLAN["views"]):
        raise ValueError("Unregistered training or development already frozen")
    pool.protocol()
    if not (
        CFG["names"] == ["self", "foreign", "empty", "repeated_current"]
        and len(SEEDS) == len(set(SEEDS)) == 3
        and CFG["exponents"] == [0, 0.25]
        and CFG["full_validation_epochs"] == CFG["epochs"]
    ):
        raise ValueError("Unknown speech readout protocol")
    stamp = signature()
    views = pool.development()
    raw = src.development()
    bases, records = projections(views, raw["train"], stamp, arm is not None)
    meta = stamp | {"projection": records}
    projected = [transform(views, bases, power) for power in CFG["exponents"]]
    del views
    if arm is not None:
        selected = calibrate(arm, projected, raw, meta, True)
        print(arm, "selected", selected["selected"], flush=True)
        return
    models = {name: calibrate(name, projected, raw, meta, False) for name in PLAN["views"]}
    if signature() != stamp:
        raise ValueError("Training source changed")
    return {"metadata": meta, "models": models}, bases


def predict(arm, views, part, record, meta, cfg=CFG):
    index = select(record["cases"])
    if index != record["selected"]:
        raise ValueError("Changed projection selection")
    x = torch.from_numpy(concatenate(views, arm, cfg["rank"]))
    trials = []
    for row in record["cases"][index]:
        path, details = case(arm, index, row["seed"], meta)
        model, stats = restore(path, details, cfg)
        if row != stats | {"file": digest(path), "seed": details["seed"]}:
            raise ValueError("Different head or development fit")
        outputs = estimate(model, x, part, stats["inverse_temperature"])
        trials.append(np.stack([outputs[k] for k in cfg["names"]]))
    return np.stack(trials)


def path_for(arm, domain):
    return pool.ROOT / "prediction" / f"{arm}.{domain}.npz"


def predictions(parts, build=False):
    if build and pool.PRED.exists():
        raise ValueError("Predictions already sealed")
    trained, bases = training()
    if committed(pool.FIT) != trained or set(parts) != set(bank.DOMAINS):
        raise ValueError("Changed development record or cohort")
    basis = pool.study.ref.inputs(parts)
    prior = committed(pool.study.ref.PRED)
    if any(v != prior[k] for k, v in basis.items()):
        raise ValueError("Changed listener population or histories")
    context = basis | {
        "development": pool.sha(pool.FIT),
        "baseline": pool.sha(bank.PRED),
        "other": pool.sha(pool.previous.PRED),
    }
    sources = {}
    records = {k: {} for k in PLAN["views"]}
    for domain in bank.DOMAINS:
        views, source = pool.sources(domain)
        sources[domain] = source
        if source["rows"] != len(parts[domain]["actors"]):
            raise ValueError("Listener count does not match predictions")
        projected = [transform(views, bases, p) for p in CFG["exponents"]]
        for arm, result in trained["models"].items():
            meta = context | {"arm": arm, "domain": domain, "arrays": source["arrays"]}
            path = path_for(arm, domain)
            expected = predict(
                arm, projected[result["selected"]], parts[domain], result, trained["metadata"]
            )
            packet = bank.block(path, meta, build)
            if packet is None:
                save(path, meta, {"logits": expected})
                packet = bank.block(path, meta, False)
            if (
                set(packet) != {"logits"}
                or packet["logits"].dtype != np.float32
                or not np.array_equal(packet["logits"], expected)
            ):
                raise ValueError("Speaker predictions differ after reload")
            records[arm][domain] = {"sha": digest(path), "shape": list(expected.shape)}
    return context | {"sources": sources, "arrays": records}


def main(command):
    if command in PLAN["views"]:
        training(command)
        return
    development = command in ("freeze", "verify")
    path = pool.FIT if development else pool.PRED
    report = (
        training()[0] if development else predictions(src.prior.panel(False), command == "capture")
    )
    if command in ("freeze", "capture"):
        write_once(path, report)
    elif committed(path) != report:
        raise ValueError("Changed speaker evaluation results")
    print(path, digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=(*PLAN["views"], "freeze", "verify", "capture", "replay"))
    torch.set_num_threads(1)
    main(cli.parse_args().command)
