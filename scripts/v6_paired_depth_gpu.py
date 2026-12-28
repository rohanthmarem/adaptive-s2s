import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

if __package__:
    from adaptive_s2s.paired_depth import arrange, deepen, ranking
    from scripts import v6_listener_fit as listener
else:
    import v6_listener_fit as listener
    from paired_depth import arrange, deepen, ranking

base = listener.base


def build(initial, depth, plan):
    if depth not in plan["arms"] or any(
        initial["config"][k] != plan["basis"][k] for k in ("layers", "heads", "width")
    ):
        raise ValueError("Expected the registered parent and depth")
    net = listener.network(initial)
    return deepen(net) if depth == "deep" else net


def rates(model, plan):
    cfg = plan["train"]
    original = plan["basis"]["layers"]
    factor = len(model.layers) // original
    if factor not in (1, 2) or factor * original != len(model.layers):
        raise ValueError("Invalid layer expansion")
    distances = {"pool": 0, "norm": 0, "down": original, "frame": original + 1}
    by_rate = {}
    for name, p in model.named_parameters():
        block, position, *_ = name.split(".")
        if block in ("listener", "head"):
            rate = cfg["head_rate"]
        else:
            distance = (
                original - 1 - int(position) // factor if block == "layers" else distances[block]
            )
            rate = cfg["body_rate"] * cfg["layer_decay"] ** distance
        by_rate.setdefault(rate, []).append(p)
    return [{"params": group, "lr": rate} for rate, group in by_rate.items()]


def schedule(data, groups, plan, seed, epoch):
    order, weight = arrange(groups, data.codes, data.train, seed, epoch)
    batch = plan["train"]["batch_size"]
    if batch % 2 or batch < 2:
        raise ValueError("Training batch size must preserve pairs")
    spec = plan["train"]["time_mask"]
    rng = np.random.default_rng([epoch, seed, 911])
    intervals = []
    for pos in range(0, len(order), batch):
        ticks = data.ticks[order[pos : pos + batch]]
        active = rng.random(len(ticks)) < spec["probability"]
        width = active * np.minimum(
            np.floor(ticks * spec["max_fraction"]).astype(np.int64), spec["width_ticks"]
        )
        start = rng.integers(ticks - width + 1)
        intervals.append(np.column_stack((start, start + width)))
    masks = np.concatenate(intervals)
    trace = hashlib.sha256()
    for array, dtype in [(order, "<i8"), (weight, "<f4"), (masks, "<i8")]:
        trace.update(array.astype(dtype).tobytes())
    return order, weight, masks, {"sha256": trace.hexdigest(), "pairs": int((weight > 0).sum())}


def audit(data, groups, plan, seed):
    return [
        schedule(data, groups, plan, seed, i)[-1] for i in range(1, plan["train"]["epochs"] + 1)
    ]


def fit(initial, data, groups, plan, depth, variant, seed):
    if variant not in plan["arms"][depth] or seed not in plan["train"]["seeds"]:
        raise ValueError("Unregistered depth experiment")
    cfg = plan["train"]
    model = build(initial, depth, plan).to(data.device)
    for part in model.modules():
        if isinstance(part, torch.nn.Dropout):
            part.p = cfg["dropout"]
    optimizer = torch.optim.AdamW(rates(model, plan), weight_decay=cfg["weight_decay"])
    initial_rates = [entry["lr"] for entry in optimizer.param_groups]
    torch.manual_seed(seed)
    size = cfg["batch_size"]
    steps = math.ceil(len(data.train) / size) * cfg["epochs"]
    step = 0
    started = time.monotonic()
    trace, grid, logits = [], [], []
    best = math.inf
    for epoch in range(cfg["epochs"] + 1):
        running = torch.zeros((), device=data.device)
        if epoch:
            order, weights, masks, record = schedule(data, groups, plan, seed, epoch)
            trace.append(record)
            mask = torch.as_tensor(masks, device=data.device)
            weights = torch.as_tensor(weights, device=data.device)
            model.train()
            for start in range(0, len(order), size):
                ids = order[start : start + size]
                frames, valid = data.batch(ids)
                left, right = mask[start : start + size].T
                pos = torch.arange(valid.shape[1], device=data.device)
                active = (pos >= left[:, None]) & (pos < right[:, None])
                frames = torch.where(
                    active.repeat_interleave(4, dim=1)[..., None], model.center, frames
                )
                ix = torch.as_tensor(ids, device=data.device)
                factor = base.multiplier(step, steps, cfg)
                for bucket, initial_rate in zip(optimizer.param_groups, initial_rates, strict=True):
                    bucket["lr"] = initial_rate * factor
                optimizer.zero_grad(set_to_none=True)
                raw = torch.stack(model(frames, valid)[:2], 1)
                labels = data.labels[ix]
                domains = data.domain[ix]
                row = listener.losses(raw, labels, domains, cfg["label_weights"])
                loss = (row * data.weight[ix]).mean()
                if variant == "paired":
                    extra = ranking(raw[:, 1], labels[:, 1], domains)
                    active_weights = weights[start // 2 : (start + size) // 2]
                    loss = loss + plan["rank"]["scale"] * (extra * active_weights).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg["clip_norm"], error_if_nonfinite=True
                )
                optimizer.step()
                running.add_(loss.detach() * len(ids))
                step += 1
        scores, summary = listener.evaluate(model, data, plan)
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
                "config": asdict(model.cfg) | {"dropout": cfg["dropout"]},
                "calibration": summary["calibration"],
            }
        print(
            depth,
            variant,
            seed,
            epoch,
            round(summary["loss"], 6),
            selected,
            round(time.monotonic() - started, 1),
            flush=True,
        )
    if not math.isfinite(best) or step != steps:
        raise ValueError("Training ended before the full schedule")
    info = {
        "selected": selected,
        "steps": step,
        "schedule": trace,
        "grid": grid,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": time.monotonic() - started,
    }
    return chosen, info, np.stack(logits)


def trials(plan, depth):
    return [(variant, seed) for seed in plan["train"]["seeds"] for variant in plan["arms"][depth]]


def run(root, job):
    request = root / "request.json"
    spec = json.loads(request.read_bytes())
    if spec["job"] != job or not torch.cuda.is_available():
        raise ValueError("Unexpected execution")
    for name, sha in spec["files"].items():
        base.restore(root, name, sha)
    plan = json.loads((root / "paired_depth_plan.json").read_bytes())
    depth = spec["depth"]
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    output = root / "results"
    output.mkdir(exist_ok=True)
    result = {
        "job": job,
        "request": base.digest(request),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "runs": {},
    }
    with np.load(root / "examples.npz", allow_pickle=False) as z:
        fields = dict(z)
    groups = fields.pop("group")
    data = listener.Examples(fields, "mixed", "cuda")
    for variant, seed in trials(plan, depth):
        name = f"{depth}.{variant}.{seed}"
        torch.cuda.reset_peak_memory_stats()
        initial = torch.load(root / f"{seed}.pt", map_location="cpu", weights_only=True)
        chosen, info, logits = fit(initial, data, groups, plan, depth, variant, seed)
        model_path = output / f"{name}.pt"
        dev = output / f"{name}.npy"
        torch.save(chosen, model_path)
        np.save(dev, logits, allow_pickle=False)
        result["runs"][name] = info | {
            "weights": base.digest(model_path),
            "predictions": base.digest(dev),
            "peak_allocated": torch.cuda.max_memory_allocated(),
        }
        del chosen, initial
        tmp = output / "receipt.next"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(output / "receipt.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    run(Path.cwd(), parser.parse_args().job)
