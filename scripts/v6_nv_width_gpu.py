import argparse
import hashlib
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from adaptive_s2s.wider_affect import widen

if __package__:
    from scripts.v6_attribute_gpu import load, materialize, sha
    from scripts.v6_nv_gpu import estimate
    from scripts.v6_nv_metrics import metrics
    from scripts.v6_nv_model import objective, pair_batches
    from scripts.v6_nv_precision import resources
    from scripts.v6_nv_storage import missing_count, obtain, pack, validate
    from scripts.v6_paths_gpu import mask_interval
else:
    from v6_attribute_gpu import load, materialize, sha
    from v6_nv_gpu import estimate
    from v6_nv_metrics import metrics
    from v6_nv_model import objective, pair_batches
    from v6_nv_precision import resources
    from v6_nv_storage import missing_count, obtain, pack, validate
    from v6_paths_gpu import mask_interval


def architecture(parent, name, plan):
    if name not in {"continued", "wide"} or name not in plan["models"]:
        raise ValueError("Unknown width experiment")
    model = (
        deepcopy(parent)
        if name == "continued"
        else widen(parent, seed=plan["initial_equivalence"]["seed"])
    )
    settings = plan["settings"][name]
    if any(
        b.heads != settings["heads"] or b.local.groups != settings["width"]
        for b in model.blocks
    ):
        raise ValueError("Unexpected encoder width")
    return model


@torch.no_grad()
def expand(parent, train, name, plan):
    test = plan["initial_equivalence"]
    model = architecture(parent, name, plan).eval()
    x, valid, _, _ = train.batch(np.arange(min(test["batch"], len(train.rows))))
    x, valid = x.cpu(), valid.cpu()
    delta = (model(x, valid) - parent.eval()(x, valid)).abs().max().item()
    if not math.isfinite(delta) or delta > test["atol"]:
        raise ValueError(f"Initial model predictions differ by {delta}")
    return model, delta


def reconstruct(parent, name, plan, out):
    snap = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
    if (
        snap["config"] != plan
        or snap["name"] != name
        or not 1 <= snap["epoch"] <= plan["train"]["epochs"]
    ):
        raise ValueError("Checkpoint protocol mismatch")
    model = architecture(parent, name, plan)
    if {n for n, p in model.named_parameters() if p.requires_grad} != set(
        snap["delta"]
    ):
        raise ValueError("Invalid trainable weights")
    model.load_state_dict(model.state_dict() | snap["delta"])
    return model.eval()


def training_step(model, x, valid, threshold):
    if valid.numel() <= threshold:
        return model(x, valid)
    features = model.frame((x - model.center) / model.scale)
    h = model.down(features.flatten(1).reshape(len(x), valid.shape[1], -1))
    for block in model.blocks:
        h, _ = checkpoint(block, h, use_reentrant=False)
    h = model.norm(h)
    return model.read((h, h), valid)


def predict(model, clips, center, scale, batch):
    result = estimate(model, clips, center, scale, batch)
    if result.shape != (len(clips.rows), 3) or not np.isfinite(result).all():
        raise ValueError("Invalid predictions")
    return result


def store(out, name, epoch, plan, active):
    dest = out / f"{name}.pt"
    temp = dest.with_suffix(".partial")
    torch.save(
        {
            "name": name,
            "config": plan,
            "epoch": epoch,
            "delta": {k: p.detach().cpu() for k, p in active.items()},
        },
        temp,
    )
    temp.replace(dest)


def optimize(model, opt, forward, limit, scaler, attempts):
    if scaler is None:
        opt.zero_grad(set_to_none=True)
        loss, stats = forward()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), limit, error_if_nonfinite=True
        )
        opt.step()
        return loss.detach(), stats.detach(), 0
    device = next(model.parameters()).device
    if device.type == "cuda":
        generator = torch.cuda.default_generators[device.index]
    else:
        generator = torch.default_generator
    state = generator.get_state()
    for retry in range(attempts + 1):
        if retry:
            generator.set_state(state)
        opt.zero_grad(set_to_none=True)
        loss, stats = forward()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit)
        if torch.isfinite(norm) & torch.isfinite(loss):
            scaler.step(opt)
            scaler.update()
            return loss.detach(), stats.detach(), retry
        scaler.update(new_scale=scaler.get_scale() * 0.5)
    raise FloatingPointError("Unrecoverable overflow, no training update skipped")


def fit(name, model, plan, train, dev, center, scale, out, mode=None):
    cfg = plan["train"]
    device = train.y.device
    batch = cfg["batch"]
    mode = mode or cfg
    cuda = device.type == "cuda"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[mode["amp"]]
    scaler = None
    if cuda and dtype == torch.float16:
        scaler = torch.amp.GradScaler("cuda", init_scale=float(mode["initial_scale"]))
    model = model.to(device)
    active = {n: p for n, p in model.named_parameters() if p.requires_grad}
    groups = [
        {
            "params": [p for n, p in active.items() if n.startswith("blocks.") == body],
            "base": cfg[field],
        }
        for body, field in ((True, "lr"), (False, "pool_lr"))
    ]
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"], fused=cuda)
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    noise = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)
    report = {
        "name": name,
        "trainable": sum(p.numel() for p in active.values()),
        "weights": sum(p.numel() for p in model.parameters()),
        "curve": [],
        "precision": mode["amp"] if cuda else "fp32",
        "overflows": 0,
    }
    total = cfg["epochs"] * math.ceil(len(train.rows) / batch)
    updates = 0
    stream = hashlib.sha256()
    best = -math.inf
    start = time.monotonic()
    print(name, len(train.rows), total, report, flush=True)
    for epoch in range(1, cfg["epochs"] + 1):
        costs = []
        model.train()
        for ids in pair_batches(
            train.groups, train.ticks, batch, cfg["sort_block_batches"], rng
        ):
            stream.update(np.asarray([len(ids)], dtype="<i8").tobytes())
            stream.update(train.rows[ids].astype("<i8").tobytes())
            x, valid, y, g = train.batch(ids)
            x = mask_interval(x, valid, model.center, cfg, noise)
            fraction = (updates + 1) / total
            factor = min(1.0, fraction / cfg["warmup"]) * (
                0.1 + 0.9 * math.cos(math.pi * fraction / 2) ** 2
            )
            for group in opt.param_groups:
                group["lr"] = group["base"] * factor

            def forward(x=x, valid=valid, y=y, g=g):
                with torch.autocast("cuda", enabled=cuda, dtype=dtype):
                    prediction = training_step(
                        model, x, valid, mode["activation_recompute_ticks"]
                    )
                return objective(prediction, (y - center) / scale, g, cfg["objective"])

            loss, parts, retried = optimize(
                model,
                opt,
                forward,
                cfg["grad_norm"],
                scaler,
                mode.get("replay_after_nonfinite_gradients", 0),
            )
            report["overflows"] += retried
            costs.append(parts)
            updates += 1
            if updates in (1, 100) or updates % 500 == 0:
                print(
                    name,
                    updates,
                    round(time.monotonic() - start, 1),
                    round(float(loss.detach()), 4),
                    flush=True,
                )
        values = predict(model, dev, center, scale, batch)
        score = metrics(dev.values, values, dev.groups, plan["evaluation"]["minimum"])
        step = {
            "step": updates,
            "dev": score,
            "elapsed": time.monotonic() - start,
            "costs": torch.stack(costs).mean(0).tolist(),
            "epoch": epoch,
        }
        report["curve"].append(step)
        print(
            name, epoch, round(score["score"], 6), round(step["elapsed"], 1), flush=True
        )
        if score["score"] > best:
            best = score["score"]
            store(out, name, epoch, plan, active)
            np.savez(out / (name + "_dev.npz"), rows=dev.rows, pred=values)
            report.update(best=best, epoch=epoch)
        (out / f"{name}.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n"
        )
    if updates != total:
        raise ValueError("Incomplete training budget")
    return report | {"updates": updates, "batches": stream.hexdigest()}


def evaluate(name, model, plan, parts, center, scale, out):
    train, dev, blind = parts
    model.to(train.y.device).eval()
    for label, data in (("dev", dev), ("hold", blind)):
        pred = predict(model, data, center, scale, plan["train"]["batch"])
        path = out / f"{name}_{label}.npz"
        if label == "dev" and name != "parent":
            with np.load(path) as handle:
                np.testing.assert_array_equal(data.rows, handle["rows"])
                np.testing.assert_allclose(pred, handle["pred"], rtol=2e-5, atol=2e-5)
        else:
            np.savez(path, rows=data.rows, pred=pred)
    model.cpu()


def run(root, out, job):
    manifest = json.loads((root / "request.json").read_bytes())
    if manifest["job"] != job or not torch.cuda.is_available():
        raise ValueError("Wrong job or accelerator")
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    for file, value in manifest["files"].items():
        materialize(root / file, value)
    mode = resources(manifest["accelerator"], root / "nv_width.json")
    if (
        mode["amp"] == "bf16"
        and not torch.cuda.is_bf16_supported()
        or mode["gpu"] == "T4"
        and "T4" not in torch.cuda.get_device_name()
        or torch.cuda.get_device_properties(0).total_memory
        < mode["minimum_gib"] * 2**30
    ):
        raise ValueError("Wrong accelerator for the paired trial")
    config = json.loads((root / "nv_extended.json").read_bytes())
    plan = json.loads((root / "nv_width.json").read_bytes())
    trial = json.loads((root / "nv_paths.json").read_bytes())
    if (
        plan["source"] != sha(root / "nv_extended.json")
        or sha(root / "expanded.npy") != config["blind_index"]
        or sha(root / "previous.npy") != plan["previous"]
    ):
        raise ValueError("Inconsistent inputs")
    table = np.load(root / "expanded.npy")
    validate(table, config["new"])
    parent = load(
        root, plan["parent"], trial, json.loads((root / "nv_growth.json").read_bytes())
    )
    base = torch.load(root / "partial12.pt", map_location="cpu", weights_only=True)
    center, scale = base["center"].cuda(), base["scale"].cuda()
    del base
    print("Ready", torch.cuda.get_device_name(), len(table), flush=True)
    start = time.monotonic()
    manifests = obtain(root, config)
    counts = {
        r["archive"]: {k: r[k] for k in ("kept", "excluded", "source")}
        for r in manifests
    }
    parts = pack(
        root / "packs",
        manifests,
        table,
        "cuda",
        np.load(root / "previous.npy"),
        out / "ledger.npy",
        cold_evaluation=mode["cold_evaluation"],
        expected_missing=missing_count(root / "nv_width.json", config, counts),
    )
    elapsed = time.monotonic() - start
    print("Assembled", [len(p.rows) for p in parts], round(elapsed, 1), flush=True)
    if parts[-1].y.count_nonzero():
        raise ValueError("Unexpected blind labels")
    evaluate("parent", parent, plan, parts, center, scale, out)
    records = {}
    for name in plan["models"][1:]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, drift = expand(parent, parts[0], name, plan)
        report = fit(name, model, plan, *parts[:2], center, scale, out, mode)
        del model
        selected = reconstruct(parent, name, plan, out)
        evaluate(name, selected, plan, parts, center, scale, out)
        records[name] = report | {
            "initial_max_abs": drift,
            "peak_bytes": torch.cuda.max_memory_allocated(),
        }
        (out / f"{name}.json").write_text(
            json.dumps(records[name], indent=2, allow_nan=False) + "\n"
        )
        del selected
    if len({r["batches"] for r in records.values()}) != 1:
        raise ValueError("Different clip orders")
    receipt = {
        "job": job,
        "request": sha(root / "request.json"),
        "execution": mode,
        "gpu": torch.cuda.get_device_name(),
        "conversion_time": elapsed,
        "elapsed": time.monotonic() - start,
        "archives": counts,
        "outputs": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "complete.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    run(Path.cwd(), Path.cwd() / "results", parser.parse_args().job)
