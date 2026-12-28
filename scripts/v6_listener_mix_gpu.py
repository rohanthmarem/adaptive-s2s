import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts import v6_exits_gpu as previous
    from scripts import v6_listener_mix_schedule as mix
else:
    import v6_exits_gpu as previous
    import v6_listener_mix_schedule as mix


base = previous.base
listener = previous.listener
ExitReader = previous.ExitReader
MaskAudit = previous.MaskAudit
loss = previous.loss
development = previous.development
calibrations = previous.calibrations


def validate_schedule(config, sample, train, seed):
    cfg = config["base"]
    length = config["epoch"]
    if (
        seed not in cfg["seeds"]
        or sample.draws.shape != (cfg["epochs"], length)
        or config["maximum_steps"] != math.ceil(length / cfg["batch_size"]) * cfg["epochs"]
        or not np.isin(sample.draws, train).all()
        or any(len(np.unique(order)) != length for order in sample.draws)
        or not np.allclose(
            sample.weight[sample.draws].astype(float).sum(axis=1), length, rtol=1e-6, atol=0
        )
    ):
        raise ValueError("Invalid mixture training schedule")


def split(arrays, config, book, device):
    source = arrays["source"]
    rotations = arrays["rotation"]
    fields = {k: v for k, v in arrays.items() if k not in ("source", "rotation")}
    data = listener.Examples(fields, "mixed", device)
    n = len(data.ticks)
    seeds = config["base"]["seeds"]
    if (
        source.shape != (n,)
        or source.dtype.kind not in "iu"
        or not np.array_equal(source != 0, fields["train"])
        or not np.array_equal(data.codes[source != 0], np.where(source < 9, source, 7)[source != 0])
        or rotations.shape != (len(seeds), n)
        or rotations.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid source or rotation map")
    for row, seed in zip(rotations, seeds, strict=True):
        if (
            mix.pin(row) != book["donors"][str(seed)]
            or not np.array_equal(np.sort(row), np.arange(n))
            or not np.array_equal(row != np.arange(n), source >= 9)
            or not np.array_equal(source[row], source)
        ):
            raise ValueError("Invalid donor assignment")
    return data, source, rotations


def prepare(data, source, rotation, mode, seed, config, book):
    if mode not in ("rotated", "aligned") or mode not in config["modes"]:
        raise ValueError("Unknown control")
    sample = mix.schedule(config, source, seed)
    if [mix.pin(row) for row in sample.draws] != book["schedules"][str(seed)][
        "permutations"
    ] or mix.pin(rotation) != book["donors"][str(seed)]:
        raise ValueError("Changed order or correspondence")
    donor = rotation if mode == "rotated" else np.arange(len(source))
    trial = copy.copy(data)
    trial.weight = torch.as_tensor(sample.weight, device=trial.device)
    trial.targets = data.targets[donor]
    trial.labels = torch.as_tensor(trial.targets, dtype=torch.float32, device=trial.device)
    if not np.array_equal(data.targets[data.dev], trial.targets[data.dev]):
        raise ValueError("Development labels changed")
    return trial, sample, donor


def trials(config):
    return [(mode, seed) for seed in config["base"]["seeds"] for mode in config["modes"]]


def fit(initial, data, plan, seed, config, sample):
    coefficients = config["coefficients"]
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
    steps = config["maximum_steps"]
    validate_schedule(config, sample, data.train, seed)
    step = 0
    started = time.monotonic()
    permutations, masks = [], []
    grid, logits = [], []
    best = math.inf
    for epoch in range(cfg["epochs"] + 1):
        running = torch.zeros((), device=data.device)
        if epoch:
            order = sample.draws[epoch - 1]
            permutations.append(mix.pin(order))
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
                "training_loss": float(running.item() / config["epoch"]) if epoch else None,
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
    config = json.loads((root / "listener_mix_plan.json").read_bytes())["schedule"]
    book = json.loads((root / "listener_mix_inputs.json").read_bytes())
    if (
        config["base"] != plan["train"]
        or config["coefficients"] != exits["loss"]["shared"]
        or config["depths"] != exits["depths"]
        or parent not in config["parents"]
        or book["plan"] != job_data["files"]["listener_mix_plan.json"]
    ):
        raise ValueError("Inconsistent listener mix comparison")
    if (
        parent not in exits["studies"]
        or exits["depths"] != list(previous.DEPTHS)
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
    data, source, rotations = split(arrays, config, book, "cuda")
    state = torch.load(root / (parent + ".pt"), map_location="cpu", weights_only=True)
    if state["config"]["width"] != exits["widths"][parent]:
        raise ValueError("Wrong starting width")
    for mode, seed in trials(config):
        key = f"{parent}.{mode}.{seed}"
        print(key, flush=True)
        torch.cuda.reset_peak_memory_stats()
        row = rotations[config["base"]["seeds"].index(seed)]
        sample, order, donor = prepare(data, source, row, mode, seed, config, book)
        chosen, info, logits = fit(state, sample, plan, seed, config, order)
        info["donor_sha256"] = mix.pin(donor)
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
