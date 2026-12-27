import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from adaptive_s2s.affect_exits import DEPTHS, ExitReader
    from scripts import v6_listener_fit as listener
else:
    import v6_listener_fit as listener
    from affect_exits import DEPTHS, ExitReader

base = listener.base


class MaskAudit:
    def __init__(self, rng):
        self.rng = rng
        self.trace = hashlib.sha256()

    def random(self, n):
        values = self.rng.random(n)
        self.trace.update(values.astype("<f8").tobytes())
        return values

    def integers(self, limits):
        values = self.rng.integers(limits)
        self.trace.update(np.stack((limits, values)).astype("<i8").tobytes())
        return values


def loss(raw, targets, classes, labels, coefficients):
    if (
        tuple(raw) != DEPTHS
        or len(coefficients) != 3
        or min(coefficients) < 0
        or not math.isclose(sum(coefficients), 1)
    ):
        raise ValueError("Invalid exit weights")
    return sum(
        weight * listener.losses(pair, targets, classes, labels)
        for weight, pair in zip(coefficients, raw.values(), strict=True)
        if weight
    )


@torch.inference_mode()
def development(reader, data, size):
    reader.eval()
    batches = []
    for i in range(0, len(data.dev), size):
        logits = reader(*data.batch(data.dev[i : i + size]))
        batches.append(torch.stack(list(logits.values())))
    return torch.cat(batches, dim=1).cpu().numpy()


def calibrations(scores, data, plan):
    if (
        scores.shape != (len(DEPTHS), len(data.dev), 2, 8)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Missing or invalid exit logits")
    return [
        listener.calibrate(raw, data.targets[data.dev, 1], data.codes[data.dev], plan["tuning"])
        for raw in scores
    ]


def fit(initial, data, plan, seed, coefficients):
    cfg = plan["train"]
    model = listener.network(initial).to(data.device)
    reader = ExitReader(model.eval())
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
    permutations, masks = [], []
    grid, logits = [], []
    best = math.inf
    for epoch in range(cfg["epochs"] + 1):
        running = torch.zeros((), device=data.device)
        if epoch:
            order = listener.epoch_order(data, seed, epoch)
            permutations.append(hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
            rng = np.random.default_rng([epoch, seed, 911])
            reader.train()
            record = MaskAudit(rng)
            for offset in range(0, len(order), size):
                ids = order[offset : offset + size]
                frames, valid = data.batch(ids)
                frames = base.augment(
                    frames, model.center, data.ticks[ids], cfg["time_mask"], record
                )
                ix = torch.as_tensor(ids, device=data.device)
                factor = base.multiplier(step, steps, cfg)
                for group, rate in zip(optimizer.param_groups, rates, strict=True):
                    group["lr"] = rate * factor
                optimizer.zero_grad(set_to_none=True)
                raw = reader(frames, valid)
                row = loss(
                    raw, data.labels[ix], data.domain[ix], cfg["label_weights"], coefficients
                )
                total = (row * data.weight[ix]).mean()
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg["clip_norm"], error_if_nonfinite=True
                )
                optimizer.step()
                running.add_(total.detach() * len(ids))
                step += 1
            masks.append(record.trace.hexdigest())
        scores = development(reader, data, size)
        checks = calibrations(scores, data, plan)
        summary = checks[-1]
        logits.append(scores)
        grid.append(
            {
                "depths": checks,
                "training_loss": float(running.item() / len(data.train)) if epoch else None,
            }
        )
        if summary["loss"] < best:
            best = summary["loss"]
            selected = epoch
            chosen = {
                "weights": {
                    k: v.detach().to(device="cpu", copy=True) for k, v in model.state_dict().items()
                },
                "config": initial["config"] | {"dropout": cfg["dropout"]},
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
            "masks": masks,
            "grid": grid,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - started,
        },
        np.stack(logits),
    )


def trials(exits):
    return [(mode, seed) for seed in exits["seed_order"] for mode in exits["regimes"]]


def run(root, job):
    request = root / "request.json"
    job_data = json.loads(request.read_bytes())
    if job_data["job"] != job or not torch.cuda.is_available():
        raise ValueError("Unexpected launch")
    for name, tag in job_data["files"].items():
        base.restore(root, name, tag)
    plan = json.loads((root / "listener_growth_plan.json").read_bytes())
    exits = json.loads((root / "exits_plan.json").read_bytes())
    parent = job_data["parent"]
    if (
        parent not in exits["studies"]
        or exits["depths"] != list(DEPTHS)
        or exits["seed_order"] != plan["train"]["seeds"]
    ):
        raise ValueError("Exit protocol mismatch")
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
    data = listener.Examples(arrays, "mixed", "cuda")
    state = torch.load(root / (parent + ".pt"), map_location="cpu", weights_only=True)
    if state["config"]["width"] != exits["widths"][parent]:
        raise ValueError("Wrong starting width")
    for mode, seed in trials(exits):
        key = f"{parent}.{mode}.{seed}"
        print(key, flush=True)
        torch.cuda.reset_peak_memory_stats()
        chosen, info, logits = fit(state, data, plan, seed, exits["loss"][mode])
        path = target / (key + ".pt")
        dev = target / (key + ".npy")
        torch.save(chosen, path)
        np.save(dev, logits, allow_pickle=False)
        result["runs"][key] = info | {
            "weights": base.digest(path),
            "predictions": base.digest(dev),
            "peak_allocated": torch.cuda.max_memory_allocated(),
        }
        print("verified", key, info["selected"], round(info["seconds"], 2), flush=True)
        del chosen, logits
        step = target / "receipt.next"
        step.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        step.replace(target / "receipt.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    run(Path.cwd(), cli.parse_args().job)
