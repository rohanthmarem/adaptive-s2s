from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from adaptive_s2s import listener_reference as features
from scripts import v6_reference_vectors as source
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

CFG = source.DESIGN["training"]
HISTORY = source.SET["history"]


@dataclass(frozen=True)
class Block:
    x: torch.Tensor
    target: torch.Tensor
    codes: torch.Tensor
    actor: np.ndarray
    weights: torch.Tensor


@dataclass(frozen=True)
class Data:
    train: Block
    dev: Block
    history: np.ndarray
    mean: np.ndarray
    std: np.ndarray


@dataclass(frozen=True)
class Fitted:
    mean: np.ndarray
    std: np.ndarray
    head: features.ReferenceHead
    stats: dict


def schedules(codes, actors, salts):
    runs = np.full((len(salts), len(codes), HISTORY), -1, np.int32)
    if codes.shape != actors.shape or set(codes) != set(source.CODES.values()):
        raise ValueError("Incomplete training domains")
    for domain, code in source.CODES.items():
        idx = np.flatnonzero(codes == code)
        names = idx.astype(str).tolist()
        for dest, salt in zip(runs, salts, strict=True):
            raw = source.prior.timeline(domain, names, actors[idx], int(salt))
            dest[idx] = np.where(raw < 0, -1, idx[raw])
    return runs


def check_schedule(histories, actors, codes):
    if (
        histories.ndim != 3
        or not len(histories)
        or histories.shape[1:] != (len(actors), HISTORY)
        or histories.dtype.kind != "i"
        or histories.min() < -1
        or histories.max() >= len(actors)
    ):
        raise ValueError("Invalid history shape")
    for draw in histories:
        used = draw >= 0
        lengths = used.sum(1)
        if np.any(np.diff(used.astype(np.int8), axis=1) > 0):
            raise ValueError("History not left aligned")
        current, pos = np.where(used)
        previous = draw[current, pos]
        if (
            np.any(actors[current] != actors[previous])
            or np.any(codes[current] != codes[previous])
            or np.any(previous == current)
        ):
            raise ValueError("Self or foreign record in training history")
        for i in np.flatnonzero(lengths):
            earlier = draw[i, : lengths[i]]
            j = earlier[-1]
            before = draw[j, : lengths[j]]
            if lengths[i] != min(HISTORY, 1 + len(before)) or not np.array_equal(
                earlier[:-1], before[max(0, len(before) - HISTORY + 1) :]
            ):
                raise ValueError("History not a chronological prefix")
        for code in source.CODES.values():
            active = codes == code
            if set(actors[active]) != set(actors[active & (lengths == 0)]) or np.sum(
                active & (lengths == 0)
            ) != len(np.unique(actors[active])):
                raise ValueError("Invalid number of first recordings")


def masses(codes):
    kinds, idx, count = torch.unique(codes, return_inverse=True, return_counts=True)
    if kinds.tolist() != [6, 7, 8]:
        raise ValueError("Unbalanced domain inventory")
    return 1.0 / (len(kinds) * count[idx].float())


def normalize(x, mean, std):
    if (
        x.ndim != 2
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or mean.shape != std.shape
        or mean.shape != (x.shape[1],)
        or not np.isfinite([mean, std]).all()
        or (std <= 0).any()
    ):
        raise ValueError("Incompatible turn summaries")
    return torch.from_numpy(np.clip((x - mean) / std, -6, 6).astype(np.float32, copy=False))


def prepare(x, raw):
    train, actor, codes, votes = (raw[k] for k in ("train", "actor", "classes", "votes"))
    if (
        len(x) != len(train)
        or votes.shape != (len(x), 8)
        or not np.isfinite(votes).all()
        or votes.min() < 0
        or not np.allclose(votes.sum(1), 1, rtol=0, atol=5e-4)
    ):
        raise ValueError("Mismatched development labels")
    source.validate_speakers(actor, train, codes)
    check_schedule(raw["history"], actor[~train], codes[~train])
    mean = x[train].mean(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(x[train].std(0, dtype=np.float64).astype(np.float32), 1e-5)
    current = normalize(x, mean, std)

    def block(mask):
        version = torch.as_tensor(codes[mask], dtype=torch.long)
        targets = torch.as_tensor(votes[mask], dtype=torch.float32)
        return Block(
            current[mask],
            targets / targets.sum(1, keepdim=True),
            version,
            actor[mask],
            masses(version),
        )

    return Data(block(train), block(~train), raw["history"], mean, std)


def row_loss(raw, targets, codes, alpha=1.0):
    prob = features.visible(raw, codes, alpha)
    if (
        not torch.isfinite(raw).all()
        or prob.shape != targets.shape
        or torch.any((targets != 0) & ~prob.isfinite())
    ):
        raise ValueError("Invisible target or invalid prediction")
    return -(targets * prob.masked_fill(~prob.isfinite(), 0)).sum(-1)


def cost(outputs, block, alpha=1.0):
    n, rows, channels = outputs.shape
    if rows != len(block.x) or not n or channels != 8:
        raise ValueError("Unequal development predictions")
    losses = row_loss(
        outputs.flatten(0, 1).double(),
        block.target.repeat(n, 1).double(),
        block.codes.repeat(n),
        alpha,
    )
    return float(losses.reshape(n, rows).mean(0) @ block.weights.double())


def scale(logits, block):
    def fn(a):
        return cost(logits, block, float(a))

    anchors = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    choices = [(fn(a), a) for a in anchors]
    at = choices.index(min(choices))
    low = anchors[max(at - 1, 0)]
    high = anchors[min(at + 1, len(anchors) - 1)]
    optimum = minimize_scalar(fn, method="bounded", bounds=(low, high))
    if not optimum.success:
        raise ValueError("Temperature optimization failed")
    loss, alpha = min([*choices, (float(optimum.fun), float(optimum.x))])
    return alpha, loss


def augment(x, hist, draw):
    total = CFG["history_drop_probability"] + CFG["same_clip_stress_probability"]
    past = torch.from_numpy(features.reference(x.numpy(), hist))
    past[draw < total] = x[draw < total] * (HISTORY / (HISTORY + 2))
    past[draw < CFG["history_drop_probability"]] = 0
    return past


def create(width, name):
    if name not in CFG["network"]:
        raise ValueError("Unknown calibration head")
    return features.ReferenceHead(width, CFG["hidden"], CFG["dropout"], name == "relative")


def learn(data, name, seed, path, meta):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr, dev = data.train, data.dev
    net = create(tr.x.shape[1], name)
    optimizer = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    prior = [torch.from_numpy(features.reference(dev.x.numpy(), h)) for h in data.history]
    losses = []
    winner = None
    for epoch in range(CFG["epochs"]):
        history = schedules(tr.codes.numpy(), tr.actor, [seed + epoch * 100003])[0]
        recent = augment(tr.x, history, rng.random(len(tr.x)))
        order = torch.from_numpy(rng.permutation(len(tr.x)))
        net.train()
        for idx in order.split(CFG["batch"]):
            optimizer.zero_grad(set_to_none=True)
            raw = net(tr.x[idx], recent[idx])
            loss = row_loss(raw, tr.target[idx], tr.codes[idx])
            weight = tr.weights[idx] * len(tr.x)
            (weight * loss).mean().backward()
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            predictions = torch.stack([net(dev.x, p) for p in prior])
            value = cost(predictions, dev)
            if not np.isfinite(value):
                raise ValueError("Nonfinite development loss")
            if not losses or value < min(losses):
                winner = (
                    {k: p.detach().cpu().numpy().copy() for k, p in net.state_dict().items()},
                    predictions,
                )
            losses.append(value)
    state, outputs = winner
    a, ce = scale(outputs, dev)
    arrays = {
        "mean": data.mean,
        "std": data.std,
        "uncalibrated_ce": np.array(losses),
        "inverse_temperature": np.array(a),
        "selected_ce": np.array(ce),
        **state,
    }
    save(path, meta, arrays)


def restore(path, meta, name):
    if not cached(path, meta):
        raise ValueError("Unmatched calibration checkpoint")
    with np.load(path, allow_pickle=False) as data:
        values = dict(data)
    mean = values.pop("mean")
    std = values.pop("std")
    losses = values.pop("uncalibrated_ce")
    ce = float(values.pop("selected_ce"))
    a = float(values.pop("inverse_temperature"))
    if (
        mean.ndim != 1
        or not len(mean)
        or std.shape != mean.shape
        or mean.dtype != np.float32
        or std.dtype != np.float32
        or not np.isfinite([mean, std]).all()
        or std.min() <= 0
        or losses.shape != (CFG["epochs"],)
        or not np.isfinite(losses).all()
        or losses.min() < 0
        or not 0.25 <= a <= 3
        or not 0 <= ce <= losses.min() + 1e-8
    ):
        raise ValueError("Invalid calibration results")
    head = create(len(mean), name)
    if any(v.dtype != np.float32 or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Invalid readout weights")
    head.load_state_dict({k: torch.from_numpy(v) for k, v in values.items()}, strict=True)
    stats = {
        "epoch": int(np.argmin(losses)) + 1,
        "uncalibrated_ce": losses.tolist(),
        "selected_ce": ce,
        "inverse_temperature": a,
        "parameters": sum(p.numel() for p in head.parameters()),
        "sha": digest(path),
    }
    return Fitted(mean, std, head.eval().requires_grad_(False), stats)


@torch.inference_mode()
def predict(trial, x, history=None, *, stress=False):
    if stress and history is not None:
        raise ValueError("Choose only one history")
    z = normalize(x, trial.mean, trial.std)
    if history is None:
        prev = z * (HISTORY / (HISTORY + 2)) if stress else torch.zeros_like(z)
    else:
        prev = torch.from_numpy(features.reference(z.numpy(), history))
    raw = trial.head(z, prev) * trial.stats["inverse_temperature"]
    if not torch.isfinite(raw).all() or raw.shape != (len(x), 8):
        raise ValueError("Invalid turn scores")
    return raw


def receipt(arm):
    if arm not in source.ARM:
        raise ValueError("Unknown frozen model")
    return source.signature(arm, "development") | {
        "fit": digest(Path(__file__)),
        "development": digest(source.path_for(arm, "development")),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


def case(arm, seed, name, stamp):
    if arm not in source.ARM or name not in CFG["network"] or seed not in CFG["seeds"]:
        raise ValueError("Unregistered training case")
    return source.ROOT / "heads" / f"{arm}.{name}.{seed}.npz", dict(stamp, seed=seed, network=name)


def train_arm(arm):
    if source.FIT.exists():
        raise ValueError("Already selected development readouts")
    stamp = receipt(arm)
    x = source.read(arm, "development", stamp["development"])
    data = prepare(x, source.development())
    for seed in CFG["seeds"]:
        for name in CFG["network"]:
            path, meta = case(arm, seed, name, stamp)
            start = perf_counter()
            if not path.exists():
                learn(data, name, seed, path, meta)
            stats = restore(path, meta, name).stats
            print(
                arm,
                seed,
                name,
                stats["epoch"],
                round(stats["selected_ce"], 6),
                round(perf_counter() - start, 2),
                flush=True,
            )
    if stamp != receipt(arm):
        raise ValueError("Development inputs changed during fitting")


def development_scores():
    raw = source.development()
    trials = {}
    for arm in source.ARM:
        stamp = receipt(arm)
        x = source.read(arm, "development", stamp["development"])
        dev = prepare(x, raw)
        results = {}
        for name in CFG["network"]:
            stats = []
            for seed in CFG["seeds"]:
                path, meta = case(arm, seed, name, stamp)
                fitted = restore(path, meta, name)
                if not np.array_equal(dev.mean, fitted.mean) or not np.array_equal(
                    dev.std, fitted.std
                ):
                    raise ValueError("Readout uses different normalization")
                pred = torch.stack(
                    [predict(fitted, x[~raw["train"]], order) for order in dev.history]
                )
                if abs(cost(pred, dev.dev) - fitted.stats["selected_ce"]) > 1e-6:
                    raise ValueError("Dev replay differs from selection")
                stats.append(fitted.stats)
            results[name] = stats
        trials[arm] = {"inputs": stamp, "heads": results}
    return trials


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=[*source.ARM, "freeze", "verify"])
    args = cli.parse_args()
    if args.arm in source.ARM:
        train_arm(args.arm)
    else:
        report = development_scores()
        if args.arm == "freeze":
            write_once(source.FIT, report)
        elif report != committed(source.FIT):
            raise ValueError("Unverified development readouts")
        print(
            {
                k: {
                    method: np.mean([e["selected_ce"] for e in entries]).item()
                    for method, entries in q["heads"].items()
                }
                for k, q in report.items()
            }
        )
