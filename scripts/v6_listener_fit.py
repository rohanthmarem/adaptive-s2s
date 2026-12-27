import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import log_softmax

if __package__:
    from scripts import v6_adaptation_gpu as base
else:
    import v6_adaptation_gpu as base


def masses(codes):
    kinds, indices, counts = np.unique(codes, return_inverse=True, return_counts=True)
    return (1.0 / (len(kinds) * counts))[indices]


class Examples(base.Examples):
    def __init__(self, data, regime, device):
        if regime not in ("english", "mixed") or set(data) != {
            "frames",
            "ticks",
            "y",
            "votes",
            "classes",
            "train",
        }:
            raise ValueError("Unexpected listener training payload")
        codes = data["classes"]
        train = data["train"]
        if (
            codes.shape != train.shape
            or codes.dtype.kind not in "iu"
            or train.dtype.kind != "b"
            or set(codes[train]) != {6, 7, 8}
            or set(codes[~train]) != {6, 7, 8}
        ):
            raise ValueError("Each corpus needs train and development rows")
        italian = codes == 7
        padded = dict(data)
        padded["classes"] = np.where(italian, 8, codes)
        super().__init__(padded, device)
        if np.any(data["y"][italian] == 6) or np.any(data["votes"][italian, 6] != 0):
            raise ValueError("Italian calm is only observable within neutral")
        self.codes = codes
        self.corpus = np.where(italian, "italian", self.corpus)
        self.domain = torch.as_tensor(codes, device=device)
        active = ~italian if regime == "english" else np.ones_like(train)
        self.train = np.flatnonzero(train & active)
        self.dev = np.flatnonzero(~train & active)
        weight = np.zeros(len(codes), dtype=np.float32)
        weight[self.train] = len(self.train) * masses(codes[self.train])
        self.weight = torch.as_tensor(weight, device=device)


def losses(raw, targets, codes, coefficients):
    logp = raw.log_softmax(-1)
    ce = -(targets * logp).sum(-1)
    neutral = torch.logaddexp(logp[:, :, 4], logp[:, :, 6])
    credit = targets[:, :, 4] * (neutral - logp[:, :, 4])
    ce = ce - torch.where((codes == 7)[:, None], credit, 0)
    return ce[:, 0] * coefficients[0] + ce[:, 1] * coefficients[1]


def objective(v, raw, targets, codes, settings, penalize=True):
    bias = v[2:]
    logits = v[0] * raw[:, 0] + v[1] * raw[:, 1] + bias
    w = masses(codes)[:, None]
    logp = log_softmax(logits, axis=1)
    responsibility = targets.copy()
    merged = codes == 7
    if merged.any():
        joint = np.logaddexp(logp[merged, 4], logp[merged, 6])
        values = targets[merged, 4]
        responsibility[merged, 4] = values * np.exp(logp[merged, 4] - joint)
        responsibility[merged, 6] = values * np.exp(logp[merged, 6] - joint)
        logp_observed = logp.copy()
        logp_observed[merged, 4] = joint
    else:
        logp_observed = logp
    diff = w * (np.exp(logp) - responsibility)
    penalty = settings["bias_penalty"] if penalize else 0.0
    cost = -np.sum(w * targets * logp_observed) + penalty * (bias @ bias)
    gradient = np.r_[np.einsum("nd,nhd->h", diff, raw), diff.sum(0) + 2 * penalty * bias]
    return float(cost), gradient


def calibrate(raw, targets, codes, settings):
    raw = raw.astype(np.float64)
    targets = targets.astype(np.float64)
    targets /= targets.sum(1, keepdims=True)
    a, b = settings["bounds"]
    args = raw, targets, codes, settings
    result = minimize(
        objective,
        np.r_[0.2, 0.8, np.zeros(8)],
        args=args,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, a)] * 2 + [(-b, b)] * 8,
        options={"maxiter": 300},
    )
    x = result.x
    if not result.success or not np.isfinite(x).all() or x[:2].sum() < 0.01:
        raise ValueError(f"Unusable calibration: {result.message}")
    loss = objective(x, *args, penalize=False)[0]
    return {
        "loss": loss,
        "calibration": {
            "temperature": float(1 / x[:2].sum()),
            "listener_weight": float(x[1] / x[:2].sum()),
            "bias": x[2:].tolist(),
        },
    }


@torch.inference_mode()
def evaluate(model, data, plan):
    model.eval()
    size = plan["train"]["batch_size"]
    blocks = []
    for offset in range(0, len(data.dev), size):
        ids = data.dev[offset : offset + size]
        blocks.append(torch.stack(model(*data.batch(ids))[:2], 1))
    raw = torch.cat(blocks).cpu().numpy()
    if raw.shape != (len(data.dev), 2, 8) or not np.isfinite(raw).all():
        raise ValueError("Incomplete development scores")
    return raw, calibrate(raw, data.targets[data.dev, 1], data.codes[data.dev], plan["tuning"])


def epoch_order(data, seed, epoch):
    return np.random.default_rng([seed, epoch]).permutation(data.train)


def orders(data, options, seed):
    return [
        hashlib.sha256(epoch_order(data, seed, i).astype("<i8").tobytes()).hexdigest()
        for i in range(1, options["epochs"] + 1)
    ]


def network(state):
    model = base.StreamingAffect(base.EncoderConfig(**state["config"]))
    model.load_state_dict(state["weights"], strict=True)
    return model


def fit(initial, data, plan, seed):
    cfg = plan["train"]
    model = network(initial).to(data.device)
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = cfg["dropout"]
    optimizer = torch.optim.AdamW(base.groups(model, "all", cfg), weight_decay=cfg["weight_decay"])
    rates = [g["lr"] for g in optimizer.param_groups]
    torch.manual_seed(seed)
    size = cfg["batch_size"]
    steps = math.ceil(len(data.train) / size) * cfg["epochs"]
    step = 0
    started = time.monotonic()
    permutations = []
    grid, logits = [], []
    best = math.inf
    for epoch in range(cfg["epochs"] + 1):
        running = torch.zeros((), device=data.device)
        if epoch:
            order = epoch_order(data, seed, epoch)
            permutations.append(hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
            rng = np.random.default_rng([epoch, seed, 911])
            model.train()
            for offset in range(0, len(order), size):
                ids = order[offset : offset + size]
                frames, valid = data.batch(ids)
                frames = base.augment(frames, model.center, data.ticks[ids], cfg["time_mask"], rng)
                ix = torch.as_tensor(ids, device=data.device)
                factor = base.multiplier(step, steps, cfg)
                for group, rate in zip(optimizer.param_groups, rates, strict=True):
                    group["lr"] = rate * factor
                optimizer.zero_grad(set_to_none=True)
                raw = torch.stack(model(frames, valid)[:2], 1)
                row = losses(raw, data.labels[ix], data.domain[ix], cfg["label_weights"])
                loss = (row * data.weight[ix]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg["clip_norm"], error_if_nonfinite=True
                )
                optimizer.step()
                running.add_(loss.detach() * len(ids))
                step += 1
        scores, summary = evaluate(model, data, plan)
        logits.append(scores)
        grid.append(
            summary | {"training_loss": float(running.item() / len(data.train)) if epoch else None}
        )
        if summary["loss"] < best:
            best = summary["loss"]
            selected = epoch
            chosen = {
                "weights": {
                    k: v.detach().to(device="cpu", copy=True) for k, v in model.state_dict().items()
                },
                "config": initial["config"] | {"dropout": cfg["dropout"]},
                "calibration": summary["calibration"],
            }
        print(
            seed,
            epoch,
            round(summary["loss"], 6),
            selected,
            round(time.monotonic() - started, 1),
            flush=True,
        )
    if not math.isfinite(best) or step != steps:
        raise ValueError("Invalid optimization")
    return (
        chosen,
        {
            "selected": selected,
            "steps": step,
            "permutations": permutations,
            "grid": grid,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - started,
        },
        np.stack(logits),
    )


def trials(plan):
    return [
        (regime, arm, seed)
        for regime in plan["comparison"]["regimes"]
        for seed in plan["train"]["seeds"]
        for arm in plan["comparison"]["arms"]
    ]


def run(root, job):
    request = root / "request.json"
    job_data = json.loads(request.read_bytes())
    if job_data["job"] != job or not torch.cuda.is_available():
        raise ValueError("Unexpected launch")
    for name, tag in job_data["files"].items():
        base.restore(root, name, tag)
    plan = json.loads((root / "listener_growth_plan.json").read_bytes())
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    target = root / "results"
    target.mkdir(exist_ok=True)
    result = {
        "job": job,
        "request": base.digest(request),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "runs": {},
    }
    with np.load(root / "examples.npz", allow_pickle=False) as bank:
        arrays = dict(bank)
    previous = None
    for regime, arm, seed in trials(plan):
        key = f"{regime}.{arm}.{seed}"
        print(key, flush=True)
        if regime != previous:
            data = Examples(arrays, regime, "cuda")
            previous = regime
        torch.cuda.reset_peak_memory_stats()
        state = torch.load(root / (arm + ".pt"), map_location="cpu", weights_only=True)
        chosen, info, logits = fit(state, data, plan, seed)
        path = target / (key + ".pt")
        dev = target / (key + ".npy")
        torch.save(chosen, path)
        np.save(dev, logits, allow_pickle=False)
        result["runs"][key] = info | {
            "weights": base.digest(path),
            "predictions": base.digest(dev),
            "peak_allocated": torch.cuda.max_memory_allocated(),
        }
        del chosen, state
        step = target / "receipt.next"
        step.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        step.replace(target / "receipt.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    run(Path.cwd(), cli.parse_args().job)
