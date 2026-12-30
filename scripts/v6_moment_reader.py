from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from adaptive_s2s import moment_attention as ma
from scripts import v6_gated_views as baseline
from scripts import v6_moment_capture as capture
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC, PLAN, FIT, ROOT = capture.SPEC, capture.PLAN, capture.FIT, capture.ROOT
PRED = SPEC.with_name("moment_attention_predictions.json")
OUT = SPEC.with_name("moment_attention_test.json")
CFG = PLAN["training"]
ARMS = CFG["arms"]
pool, prior, pca = baseline.pool, baseline.prior, baseline.pca
ref = prior.ref
SEEDS, DOMAINS = baseline.SEEDS, baseline.DOMAINS


def signature():
    other = baseline.design()
    if (
        list(SEEDS) != CFG["seeds"]
        or list(DOMAINS) != PLAN["data"]["domains"]
        or any(
            CFG[k] != other[k]
            for k in (
                "exponents",
                "epochs",
                "names",
                "rank",
                "hidden",
                "batch",
                "dropout",
                "whole_view_dropout",
                "weight_decay",
                "fusion",
                "lr",
                "auxiliary",
            )
        )
        or set(ARMS) != {"ordered", "permuted", "content", "uniform"}
    ):
        raise ValueError("Changed training recipe")
    paths = [
        Path("scripts/v6_moment_reader.py"),
        Path("src/adaptive_s2s/moment_attention.py"),
        capture.receipt(pool.DEV),
    ]
    return {
        "source": capture.signature(),
        "reader": {str(p): pool.sha(p) for p in paths},
    }


def moments(split, rows):
    capture.require(split, False)
    packet = committed(capture.receipt(split))
    pins = capture.signature()
    inventory = capture.old_record(split)
    names = sorted(inventory["parts"])
    root = ROOT / split
    if (
        packet["pins"] != pins
        or packet["split"] != split
        or packet["rows"] != rows
        or inventory["rows"] != rows
        or sorted(packet["blocks"]) != names
        or capture.prefix(root, names) != len(names)
    ):
        raise ValueError("Changed feature order or capture")
    pieces = []
    lengths = []
    with pool.recordings(split) as groups:
        for name, (marker, *_) in zip(names, capture.segments(groups), strict=True):
            if name != f"{len(lengths):05d}.npz":
                raise ValueError("Unexpected recording offset")
            stamp = marker | {
                "pins": pins,
                "split": split,
                "source": inventory["parts"][name],
            }
            pieces.append(capture.checked(root / name, stamp, packet["blocks"][name]))
            lengths.extend(marker["ticks"])
    if len(lengths) != rows or sum(lengths) != packet["ticks"]:
        raise ValueError("Incomplete feature capture")
    return ma.MomentBank(
        np.concatenate(pieces), np.array(lengths), CFG["attention"]["permutation_seed"]
    )


def partition(bank, train):
    if (
        train.dtype != np.bool_
        or train.shape != (len(bank.lengths),)
        or train.all()
        or not train.any()
    ):
        raise ValueError("Invalid training mask for tick bank")
    return torch.from_numpy(np.flatnonzero(train)), torch.from_numpy(
        np.flatnonzero(~train)
    )


def network(arm, cfg):
    return ma.MomentReader(
        arm, cfg["hidden"], cfg["fusion"], cfg["dropout"], cfg["whole_view_dropout"]
    )


def risk(joint, individual, target, codes, weight):
    n = ma.MomentReader.count
    if individual.shape != (len(joint), n, 8):
        raise ValueError("Missing individual view")
    per_view = ref.row_loss(
        individual.flatten(0, 1),
        target.repeat_interleave(n, 0),
        codes.repeat_interleave(n),
    ).reshape(-1, n)
    return ref.row_loss(joint, target, codes) + weight * per_view.mean(1)


def learn(data, bank, mask, seed, path, meta, cfg=CFG):
    train, val = partition(bank, mask)
    if len(train) != len(data.train.x) or len(val) != len(data.dev.x):
        raise ValueError("Mismatched panel")
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Checkpoint already exists")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr, dev = data.train, data.dev
    model = network(meta["arm"], cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    reference = prior.references(data)
    losses = []
    for epoch in range(cfg["epochs"]):
        history = ref.schedules(tr.codes.numpy(), tr.actor, [seed + epoch * 100003])[0]
        recent = ref.augment(tr.x, history, rng.random(len(tr.x)))
        order = torch.from_numpy(rng.permutation(len(tr.x)))
        model.train()
        for idx in order.split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            output, views = model(
                tr.x[idx], recent[idx], model.pool(bank.batch(train[idx]))
            )
            loss = risk(output, views, tr.target[idx], tr.codes[idx], cfg["auxiliary"])
            (tr.weights[idx] * len(tr.x) * loss).mean().backward()
            optimizer.step()
        bound = model.eval().bind(bank, val, dev.x, cfg["batch"])
        predictions = prior.validation(bound, dev.x, reference)
        value = ref.cost(predictions, dev)
        if not np.isfinite(value):
            raise ValueError("Nonfinite development loss")
        if not losses or value < min(losses):
            state = {
                k: p.detach().cpu().numpy().copy()
                for k, p in model.state_dict().items()
            }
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


def reload(path, meta, cfg=CFG):
    data = prior.bank.block(path, meta, False)
    model = network(meta["arm"], cfg)
    state = model.state_dict()
    if set(data) != set(state) | {"score", "trace", "inverse_temperature"} or any(
        v.dtype.kind != "f" or not np.isfinite(v).all() for v in data.values()
    ):
        raise ValueError("Invalid checkpoint contents")
    if any(
        data[k].shape != v.shape or data[k].dtype != np.float32
        for k, v in state.items()
    ):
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


def audit(net, data, bank, mask, record, cfg=CFG):
    _, val = partition(bank, mask)
    model = net.bind(bank, val, data.dev.x, cfg["batch"])
    prior.audit(model, data, record)


def case(arm, index, seed, stamp):
    if (
        arm not in ARMS
        or type(index) is not int
        or index not in range(len(CFG["exponents"]))
        or seed not in SEEDS
    ):
        raise ValueError("Unknown trial")
    path = ROOT / "heads" / f"{arm}.{index}.{seed}.npz"
    return path, stamp | {
        "arm": arm,
        "pooling": ARMS[arm],
        "power": CFG["exponents"][index],
        "seed": seed,
    }


def restore(arm, index, seed, stamp, cfg=CFG):
    path, meta = case(arm, index, seed, stamp)
    model, info = reload(path, meta, cfg)
    return model, info | {"seed": seed, "file": digest(path)}


def calibrate(arm, projected, raw, bank, stamp, deadline=None):
    if len(projected) != len(CFG["exponents"]):
        raise ValueError("Incomplete projection grid")
    groups = []
    for index, views in enumerate(projected):
        panel = prior.prepare(pca.join(views, "late"), raw)
        cases = []
        for seed in SEEDS:
            path, meta = case(arm, index, seed, stamp)
            if (
                deadline is not None
                and not path.exists()
                and not path.with_suffix(".json").exists()
            ):
                start = perf_counter()
                if start >= deadline:
                    print("Paused", arm, index, seed, flush=True)
                    return None
                learn(panel, bank, raw["train"], seed, path, meta)
                print(arm, index, seed, round(perf_counter() - start, 2), flush=True)
            net, record = restore(arm, index, seed, stamp)
            audit(net, panel, bank, raw["train"], record)
            cases.append(record)
        groups.append(cases)
    return {"selected": prior.select(groups), "cases": groups}


def training(arm=None, seconds=None):
    if arm is not None and (
        FIT.exists() or arm not in ["fit", "preflight", *ARMS] or not seconds
    ):
        raise ValueError("Unregistered or completed training")
    start = perf_counter()
    pins = signature()
    raw = prior.src.development()
    projected, bases, hashes = pca.development(
        raw["train"], baseline.signature(), False
    )
    frozen = committed(pool.FIT)
    if frozen["metadata"] != baseline.signature() | {"projection": hashes}:
        raise ValueError("Changed projection geometry")
    bank = moments(pool.DEV, len(raw["train"]))
    if not np.array_equal(raw["ticks"], bank.lengths.numpy()):
        raise ValueError("Recording durations disagree")
    if arm == "preflight":
        for key in ("late", "gated"):
            replay = baseline.calibrate(key, projected, raw, frozen["metadata"], False)
            if replay != frozen["models"][key]:
                raise ValueError("Changed baseline")
            print("Replayed", key, len(SEEDS) * len(projected), flush=True)
        if signature() != pins:
            raise ValueError("Input files changed")
        return None
    stamp = pins | {"projection": hashes}
    models = {}
    for key in ARMS:
        if arm not in (None, "fit", key):
            continue
        result = calibrate(
            key, projected, raw, bank, stamp, start + seconds if seconds else None
        )
        if result is None:
            return None
        models[key] = result
        if arm is not None:
            group = result["cases"][result["selected"]]
            print(
                key,
                result["selected"],
                [round(r["score"], 6) for r in group],
                round(perf_counter() - start, 2),
                flush=True,
            )
    if signature() != pins:
        raise ValueError("Changed listener inputs")
    if arm is not None:
        print("Complete", list(models), flush=True)
        return None
    return {"metadata": stamp, "models": models}, bases


def readers(arm, model, stamp, cfg=CFG):
    index = baseline.chosen(model)
    outputs = []
    if [x["seed"] for x in model["cases"][index]] != list(SEEDS):
        raise ValueError("Seed order changed")
    for expected in model["cases"][index]:
        net, info = restore(arm, index, expected["seed"], stamp, cfg)
        if info != expected:
            raise ValueError("Changed selected acoustic readout")
        outputs.append((net, info["inverse_temperature"]))
    return outputs


def predict(arm, projected, part, bank, model, stamp):
    if len(projected) != len(CFG["exponents"]):
        raise ValueError("Missing prediction projections")
    x = torch.from_numpy(pca.join(projected[baseline.chosen(model)], "late"))
    if len(x) != len(bank.lengths):
        raise ValueError("Turn count does not match pooled views")
    trials = []
    for net, temperature in readers(arm, model, stamp):
        bound = net.bind(bank, torch.arange(len(x)), x, CFG["batch"])
        logits = prior.estimate(bound, x, part, temperature)
        trials.append(np.stack([logits[name] for name in CFG["names"]]))
    return np.stack(trials)


def path_for(arm, domain):
    if arm not in ARMS or domain not in DOMAINS:
        raise ValueError("Unknown model or split")
    return ROOT / "predictions" / f"{arm}.{domain}.npz"


def predictions(parts, build=False):
    if set(parts) != set(DOMAINS) or not FIT.is_file() or (build and PRED.exists()):
        raise ValueError("Incomplete fit, invalid panel or already sealed")
    trained, bases = training()
    if trained != committed(FIT):
        raise ValueError("Listener fit changed")
    previous = committed(pool.PRED)
    population = pool.existing.study.ref.inputs(parts)
    if any(previous[k] != v for k, v in population.items()):
        raise ValueError("Different partition")
    stamp = population | {"fit": pool.sha(FIT), "baseline": pool.sha(pool.PRED)}
    sources, arrays = {}, {arm: {} for arm in ARMS}
    for domain in DOMAINS:
        data, source = pool.combine(domain)
        if source != previous["sources"][domain] or source["rows"] != len(
            parts[domain]["actors"]
        ):
            raise ValueError("Historical speech changed")
        projected = pca.transform(data, bases)
        del data
        bank = moments(domain, source["rows"])
        sources[domain] = {
            "ticks": pool.sha(capture.receipt(domain)),
            "views": source["hashes"],
            "rows": source["rows"],
        }
        for arm, model in trained["models"].items():
            z = predict(arm, projected, parts[domain], bank, model, trained["metadata"])
            info = stamp | {"arm": arm, "domain": domain, "source": sources[domain]}
            arrays[arm][domain] = baseline.seal(path_for(arm, domain), info, z, build)
        del bank, projected
    return stamp | {"sources": sources, "arrays": arrays}


def main(command, seconds):
    if command in ARMS or command in ("preflight", "fit"):
        if not 0 < seconds <= 900:
            raise ValueError("Require a positive runtime budget")
        training(command, seconds)
        return
    dev = command in ("freeze", "verify")
    path = FIT if dev else PRED
    result = (
        training()[0]
        if dev
        else predictions(prior.src.prior.panel(False), command == "capture")
    )
    if command in ("freeze", "capture"):
        write_once(path, result)
    elif committed(path) != result:
        raise ValueError("Changed acoustic predictions")
    print(command, digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "command",
        choices=[*ARMS, "preflight", "fit", "freeze", "verify", "capture", "replay"],
    )
    cli.add_argument("--seconds", type=int, default=855)
    opts = cli.parse_args()
    torch.set_num_threads(1)
    main(opts.command, opts.seconds)
