import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.attribute_paths import AttributePaths

if __package__:
    from scripts.v6_nv_gpu import estimate, restore, sha, training_data
    from scripts.v6_nv_metrics import metrics
    from scripts.v6_nv_model import objective, pair_batches
else:
    from v6_nv_gpu import estimate, restore, sha, training_data
    from v6_nv_metrics import metrics
    from v6_nv_model import objective, pair_batches


def origin(root, config):
    source = root / (config["parent"] + ".pt")
    if sha(source) != config["parent_ref"]["sha"]:
        raise ValueError("Podcast parent changed")
    snap = torch.load(source, map_location="cpu", weights_only=True)
    if snap["arm"] != config["parent"]:
        raise ValueError("Wrong podcast parent")
    growth = json.loads((root / "nv_growth.json").read_bytes())
    return restore(snap, growth, root, "cpu"), snap["center"], snap["scale"]


def rebuild(parent, snap, config):
    if snap["config"] != config or snap["path"] not in config["paths"]:
        raise ValueError("Unregistered continuation")
    model = AttributePaths(parent, snap["path"])
    if {n for n, p in model.named_parameters() if p.requires_grad} != set(
        snap["delta"]
    ):
        raise ValueError("Incomplete trainable weights")
    model.load_state_dict(model.state_dict() | snap["delta"])
    return model.eval()


def mask_interval(x, valid, center, options, generator):
    random = torch.rand(len(valid), 3, device=x.device, generator=generator)
    lengths = valid.sum(1)
    size = torch.minimum(
        (random[:, 0] * options["mask_ticks"]).long() + 1, (lengths - 1).clamp_min(0)
    )
    begin = (random[:, 1] * (lengths - size + 1)).long()
    index = torch.arange(valid.shape[1], device=x.device).unsqueeze(0) - begin[:, None]
    masked = (
        (index >= 0)
        & (index < size[:, None])
        & (random[:, 2:] < options["mask_probability"])
        & valid
    )
    return torch.where(masked.repeat_interleave(4, dim=1).unsqueeze(2), center, x)


def fit(parent, path, config, train, dev, center, scale, out):
    cfg = config["train"]
    device = train.y.device
    cuda = device.type == "cuda"
    center, scale = center.to(device), scale.to(device)
    rng = np.random.default_rng(cfg["seed"])
    model = AttributePaths(parent, path).to(device)
    torch.manual_seed(cfg["seed"])
    noise = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)
    active = {n: p for n, p in model.named_parameters() if p.requires_grad}
    n_blocks = sum(b.training for b in model.blocks)
    if n_blocks != len(parent.body.layers):
        raise ValueError("Unmatched block counts")
    groups = [
        {
            "params": [p for n, p in active.items() if n.startswith("blocks.") == body],
            "base": cfg[key],
        }
        for body, key in [(True, "lr"), (False, "pool_lr")]
    ]
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=1024)
    total = cfg["epochs"] * math.ceil(len(train.groups) / cfg["batch"])
    report = {
        "path": path,
        "trainable": sum(p.numel() for p in active.values()),
        "weights": sum(p.numel() for p in model.parameters()),
        "curve": [],
    }
    print(path, report, flush=True)
    best = -math.inf
    updates = 0
    start = time.monotonic()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        costs = []
        for ids in pair_batches(
            train.groups, train.ticks, cfg["batch"], cfg["sort_block_batches"], rng
        ):
            x, valid, y, g = train.batch(ids)
            x = mask_interval(x, valid, model.center, cfg, noise)
            fraction = (updates + 1) / total
            factor = min(1.0, fraction / cfg["warmup"]) * (
                0.1 + 0.9 * math.cos(math.pi * fraction / 2) ** 2
            )
            for group in opt.param_groups:
                group["lr"] = group["base"] * factor
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda, dtype=torch.float16):
                prediction = model(x, valid)
            loss, parts = objective(
                prediction, (y - center) / scale, g, cfg["objective"]
            )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["grad_norm"], error_if_nonfinite=True
            )
            scaler.step(opt)
            scaler.update()
            costs.append(parts.detach())
            updates += 1
        values = estimate(model, dev, center, scale, cfg["batch"])
        score = metrics(dev.values, values, dev.groups, config["evaluation"]["minimum"])
        summary = {
            "step": updates,
            "dev": score,
            "elapsed": time.monotonic() - start,
            "costs": torch.stack(costs).mean(0).tolist(),
            "epoch": epoch,
        }
        report["curve"].append(summary)
        print(
            path,
            epoch,
            round(score["score"], 5),
            round(summary["elapsed"], 1),
            flush=True,
        )
        if score["score"] > best:
            best = score["score"]
            torch.save(
                {
                    "path": path,
                    "config": config,
                    "epoch": epoch,
                    "delta": {
                        name: parameter.detach().cpu()
                        for name, parameter in active.items()
                    },
                },
                out / (path + ".pt"),
            )
            np.savez(out / (path + "_dev.npz"), pred=values)
            report.update(best=best, epoch=epoch)
    if total != updates:
        raise ValueError("Wrong training length")
    return report | {"updates": updates}


def run(folder, output, job):
    manifest = json.loads((folder / "request.json").read_bytes())
    if manifest["job"] != job or any(
        sha(folder / key) != value for key, value in manifest["files"].items()
    ):
        raise ValueError("Wrong run or corrupted file")
    config = json.loads((folder / "nv_paths.json").read_bytes())
    if not torch.cuda.is_available() or set(manifest["data"]) != set(
        config["input_phases"]
    ):
        raise ValueError("Invalid splits or GPU unavailable")
    parent, center, scale = origin(folder, config)
    output.mkdir(parents=True, exist_ok=True)
    train, dev = training_data(manifest["data"], folder, "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.testing.assert_close(train.y.mean(0).cpu(), center)
    torch.testing.assert_close(train.y.std(0).cpu(), scale)
    device = torch.cuda.get_device_name()
    x, v, _, _ = dev.batch([0, 1, 2, 3])
    with torch.no_grad():
        expected = parent.to("cuda")(x, v)
        for path in config["paths"]:
            fresh = AttributePaths(parent, path).eval()
            torch.testing.assert_close(fresh(x, v), expected, atol=1.0e-5, rtol=1.0e-5)
            del fresh
        parent.cpu()
    counts = set()
    for path in config["paths"]:
        torch.cuda.reset_peak_memory_stats()
        report = fit(parent, path, config, train, dev, center, scale, output)
        counts.add(report["trainable"])
        snap = torch.load(
            output / (path + ".pt"), map_location="cpu", weights_only=True
        )
        replay = rebuild(parent, snap, config).to("cuda")
        replayed = estimate(
            replay, dev, center.to("cuda"), scale.to("cuda"), config["train"]["batch"]
        )
        with np.load(output / (path + "_dev.npz")) as stored:
            err = float(np.max(abs(stored["pred"] - replayed)))
        if not err < 1.0e-5 or len(counts) != 1 or report["epoch"] != snap["epoch"]:
            raise ValueError("Invalid snapshot or unmatched trial")
        report.update(
            request=sha(folder / "request.json"),
            device=device,
            peak_bytes=torch.cuda.max_memory_allocated(),
            reload_error=err,
        )
        (output / (path + ".json")).write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n"
        )
        del replay, snap
    artifacts = {
        p.name: sha(p)
        for p in output.iterdir()
        if p.is_file() and p.name != "complete.json"
    }
    (output / "complete.json").write_text(
        json.dumps({"job": job, "outputs": artifacts}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    run(Path("/content"), Path("/content/results"), args.job)
