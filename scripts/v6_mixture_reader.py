from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from adaptive_s2s import vote_mixture as vm
from scripts import v6_consensus_reader as original
from scripts import v6_gated_score
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC = Path("experiments/encoder_v6/vote_mixture_plan.json")
PLAN = json.loads(SPEC.read_bytes())
CFG = PLAN["training"]
ARMS = PLAN["views"]
BASE_VIEW = {name: name if name in original.ARMS else "plain" for name in ARMS}
SEEDS = original.SEEDS
DOMAINS = original.DOMAINS
prior = original.prior
ref = original.ref
pool = original.pool
ROOT = Path("out/encoder_v6/vote_mixture")
FIT = SPEC.with_name("vote_mixture_fit.json")
PRED = SPEC.with_name("vote_mixture_predictions.json")
OUT = SPEC.with_name("vote_mixture_test.json")


def signature():
    frozen = original.signature()
    if (
        pool.sha(SPEC)
        != "88d10e4cf69cb906d7779c2effc3eb4f755e03f92961237f38231670b52f9252"
        or any(pool.sha(Path(p)) != expected for p, expected in PLAN["pins"].items())
        or PLAN["data"] != original.PLAN["data"]
        or any(names != original.ARMS[BASE_VIEW[k]] for k, names in ARMS.items())
        or any(
            CFG[k] != original.CFG[k]
            for k in CFG
            if k not in {"design", "loss", "intervention"}
        )
    ):
        raise ValueError(
            "Vote mixtures require the original projection and matched readers"
        )
    paths = (
        SPEC,
        original.FIT,
        original.PRED,
        Path("src/adaptive_s2s/vote_mixture.py"),
        Path("scripts/v6_mixture_reader.py"),
        Path("scripts/v6_mixture_score.py"),
        Path("tests/test_vote_mixture.py"),
        Path("tests/test_v6_mixture_reader.py"),
    )
    return frozen | {str(p): pool.sha(p) for p in paths}


def join(views, arm, rank):
    if arm not in ARMS:
        raise ValueError("Unexpected vote mixture control")
    return original.join(views, BASE_VIEW[arm], rank)


def check_plain(observed, expected):
    def statistics(run):
        return run["selected"], [
            [{k: v for k, v in trial.items() if k != "file"} for trial in group]
            for group in run["cases"]
        ]

    if statistics(observed) != statistics(expected):
        raise ValueError("Single branch training no longer reproduces the original fit")


def network(cfg):
    return vm.VoteMixture(
        cfg["rank"],
        cfg["hidden"],
        cfg["fusion"],
        cfg["dropout"],
        cfg["whole_view_dropout"],
    )


def reload(path, meta, cfg=CFG):
    if meta["arm"] not in ARMS:
        raise ValueError("Unregistered mixture checkpoint")
    if meta["arm"] == "plain":
        return original.reload(path, meta, original.CFG | cfg)
    data = prior.bank.block(path, meta, False)
    model = network(cfg)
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


def objective(arm, branches, target, codes, cfg):
    output, views = branches.predictions()
    loss = original.risk(output, views, target, codes, cfg["auxiliary"])
    if arm == "capacity":
        return loss
    branch_loss = vm.auxiliary(branches, target, codes, split=arm != "same")
    return loss + cfg["intervention"]["auxiliary_scale"] * branch_loss


def learn(data, seed, arm, path, meta, cfg=CFG):
    if arm not in ARMS:
        raise ValueError("Unregistered treatment")
    if arm == "plain":
        return original.learn(data, seed, arm, path, meta, original.CFG | cfg)
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Checkpoint already exists")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr, dev = data.train, data.dev
    model = network(cfg)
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
            branches = model.branches(tr.x[idx], recent[idx])
            loss = objective(arm, branches, tr.target[idx], tr.codes[idx], cfg)
            (tr.weights[idx] * len(tr.x) * loss).mean().backward()
            optimizer.step()
        predictions = prior.validation(model, dev.x, reference)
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
        "views": ARMS[arm],
        "power": CFG["exponents"][index],
        "seed": seed,
    }


def restore(arm, index, seed, stamp, cfg, panel=None):
    path, meta = case(arm, index, seed, stamp)
    if (
        panel is not None
        and not path.exists()
        and not path.with_suffix(".json").exists()
    ):
        learn(panel, seed, arm, path, meta, cfg)
    model, info = reload(path, meta, cfg)
    return model, info | {"seed": seed, "file": digest(path)}


def calibrate(arm, projected, raw, stamp, build, cfg=CFG):
    if len(projected) != len(cfg["exponents"]):
        raise ValueError("Missing training projections")
    groups = []
    for index, values in enumerate(projected):
        panel = prior.prepare(join(values, arm, cfg["rank"]), raw)
        records = []
        for seed in SEEDS:
            model, info = restore(
                arm, index, seed, stamp, cfg, panel if build else None
            )
            prior.audit(model, panel, info)
            records.append(info)
        groups.append(records)
    return {"selected": prior.select(groups), "cases": groups}


def training(arm=None, seconds=None):
    if arm is not None and (FIT.exists() or arm not in ["fit", "preflight", *ARMS]):
        raise ValueError("Invalid training request")
    start = perf_counter()
    stamp = signature()
    raw = prior.src.development()
    projected, bases, hashes = original.project(raw)
    if arm == "preflight":
        original.replay_baselines(projected, raw)
        sample = prior.prepare(join(projected[0], "split", CFG["rank"]), raw).train
        first, second, mass = vm.decompose(sample.target, True)
        if not torch.allclose(first + second, sample.target) or not (mass < 1).any():
            raise ValueError("Missing listener disagreement")
        print(
            "Development disagreement",
            int((mass < 1).sum()),
            "of",
            len(mass),
            flush=True,
        )
        if stamp != signature():
            raise ValueError("Changed input files")
        return None
    meta = stamp | {"projection": hashes}
    models = {}
    for key in ARMS:
        if arm not in (None, "fit", key):
            continue
        if seconds is not None and perf_counter() - start >= seconds:
            print("Paused", key, flush=True)
            return None
        selected = calibrate(key, projected, raw, meta, arm is not None)
        if key == "plain":
            check_plain(selected, committed(original.FIT)["models"]["plain"])
        models[key] = selected
        if arm is not None:
            print(
                key, selected["selected"], round(perf_counter() - start, 2), flush=True
            )
    if signature() != stamp:
        raise ValueError("Model inputs changed")
    if arm is not None:
        print("Complete", list(models), flush=True)
        return None
    return {"metadata": meta, "models": models}, bases


def readers(arm, model, stamp, cfg=CFG):
    index = original.baseline.chosen(model)
    outputs = []
    if [x["seed"] for x in model["cases"][index]] != list(SEEDS):
        raise ValueError("Seed order changed")
    for expected in model["cases"][index]:
        net, info = restore(arm, index, expected["seed"], stamp, cfg)
        if info != expected:
            raise ValueError("Changed selected vote mixture readout")
        outputs.append((net, info["inverse_temperature"]))
    return outputs


def predict(arm, projected, part, model, stamp, cfg=CFG):
    if len(projected) != len(cfg["exponents"]):
        raise ValueError("Incomplete prediction grid")
    columns = projected[original.baseline.chosen(model)]
    x = torch.from_numpy(join(columns, arm, cfg["rank"]))
    trials = []
    for net, temperature in readers(arm, model, stamp, cfg):
        logits = prior.estimate(net, x, part, temperature)
        trials.append(np.stack([logits[name] for name in cfg["names"]]))
    return np.stack(trials)


def path_for(arm, domain):
    if arm not in ARMS or domain not in DOMAINS:
        raise ValueError("Invalid arm or corpus")
    return ROOT / "predictions" / f"{arm}.{domain}.npz"


def predictions(parts, build=False):
    if set(parts) != set(DOMAINS) or not FIT.is_file() or (build and PRED.exists()):
        raise ValueError("Require a full panel after development selection")
    trained, bases = training()
    if committed(FIT) != trained:
        raise ValueError("Development estimates changed")
    expected = original.deep.lineage.deep(parts, pool.sha(pool.FIT))
    stamp = original.deep.lineage.successor(
        expected, committed(pool.PRED), pool.sha(FIT), pool.sha(pool.PRED)
    )
    old = committed(original.PRED)
    if old["trajectory"] != stamp["trajectory"] or old["fit"] != pool.sha(original.FIT):
        raise ValueError("Changed histories or calibration on comparison run")
    sources = {}
    arrays = {arm: {} for arm in ARMS}
    for domain in DOMAINS:
        data, source = original.features(domain)
        if source != old["sources"][domain] or source["rows"] != len(
            parts[domain]["actors"]
        ):
            raise ValueError("Changed speaker order")
        projected = [
            {key: original.pca.reduce(bases[key], v, power) for key, v in data.items()}
            for power in CFG["exponents"]
        ]
        del data
        sources[domain] = source
        for arm, model in trained["models"].items():
            z = predict(arm, projected, parts[domain], model, trained["metadata"])
            if arm == "plain":
                expected_logits = v6_gated_score.load(
                    original.path_for(arm, domain), old["arrays"][arm][domain]
                )
                if not np.array_equal(z, expected_logits):
                    raise ValueError("Changed single branch predictions")
            info = stamp | {"domain": domain, "arm": arm, "views": source["hashes"]}
            arrays[arm][domain] = original.baseline.seal(
                path_for(arm, domain), info, z, build
            )
        del projected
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
