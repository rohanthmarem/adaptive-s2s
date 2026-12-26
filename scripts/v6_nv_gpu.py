import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.streaming_affect import AttentivePool, EncoderConfig, StreamingAffect

if __package__:
    from scripts.v6_nv_metrics import metrics
    from scripts.v6_nv_model import PodcastModel, objective, pair_batches
else:
    from v6_nv_metrics import metrics
    from v6_nv_model import PodcastModel, objective, pair_batches


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Clips:
    def __init__(self, index, folder, device):
        parts = []
        for record in index["shards"]:
            path = folder / record["name"]
            if path.parent != folder or sha(path) != record["sha"]:
                raise ValueError("Podcast input checksum mismatch")
            with np.load(path) as z:
                n, m = record["clips"], record["ticks"]
                x, ticks, values = z["x"], z["ticks"], z["values"]
                groups, seen = z["groups"], z["seen"]
                if (x.shape != (m * 4, 42) or ticks.shape != (n,) or int(ticks.sum()) != m
                        or np.any(ticks <= 0) or values.shape != (n, 3) or groups.shape != seen.shape
                        or groups.shape != (n,) or not np.isfinite(values).all() or not np.isfinite(x).all()):
                    raise ValueError("Invalid podcast array")
                parts.append((ticks, groups, values, seen, torch.from_numpy(x).to(device)))
        counts, ids, targets, masks, frames = zip(*parts, strict=True)
        self.ticks = np.concatenate(counts)
        self.groups = np.concatenate(ids)
        self.values = np.concatenate(targets)
        self.seen = np.concatenate(masks)
        self.offsets = np.cumsum(np.r_[0, self.ticks[:-1]])
        self.frames = torch.cat(frames).reshape(-1, 4, 42)
        self.y = torch.from_numpy(self.values).to(device)
        self.labels = torch.from_numpy(self.groups).to(device)

    def batch(self, ids):
        device = self.frames.device
        lengths = self.ticks[ids]
        idx = torch.as_tensor(ids, device=device)
        times = torch.arange(int(lengths.max()), device=device)[None]
        valid = times < torch.as_tensor(lengths[:, None], device=device)
        indices = times + torch.as_tensor(self.offsets[ids, None], device=device)
        x = self.frames[indices.masked_fill(~valid, 0)].float()
        x = x.masked_fill(~valid[:, :, None, None], 0)
        return x.flatten(1, 2), valid, self.y[idx], self.labels[idx]


def training_data(index, folder, device):
    if set(index) != {"train", "dev"} or any(p["phase"] != k for k, p in index.items()):
        raise ValueError("Invalid training split")
    train, dev = [Clips(index[p], folder, device) for p in ("train", "dev")]
    if np.intersect1d(train.groups, dev.groups).size:
        raise ValueError("Shared training and development recording")
    return train, dev


class FrozenReference(torch.nn.Module):
    def __init__(self, backbone=None):
        super().__init__()
        self.backbone = backbone
        if backbone is not None:
            backbone.requires_grad_(False).eval()
        width = backbone.event_head.in_features if backbone is not None else 4 * 42
        self.pool = AttentivePool(width)
        self.regressor = torch.nn.Linear(2 * width, 3)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def forward(self, frames, valid):
        if self.backbone is None:
            h = frames.reshape(len(frames), valid.shape[1], -1)
        else:
            h = self.backbone.encode_ticks(frames)
        return self.regressor(self.pool(h, valid))


def load_parent(arm, cfg, folder):
    spec = cfg["arms"][arm]
    key = spec["encoder"]
    if key == "acoustic_frames":
        return FrozenReference()
    path = folder / f"{key}.pt"
    if sha(path) != cfg["initial"][key]:
        raise ValueError("Changed encoder parent")
    if key == "v5":
        from adaptive_s2s.causal_prosody import load_causal_student

        return FrozenReference(load_causal_student(path)[0])
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = StreamingAffect(EncoderConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["weights"])
    return PodcastModel(model, train_last=spec["train_last"], insert_after=spec["insert_after"])


def restore(snap, cfg, folder, device):
    model = load_parent(snap["arm"], cfg, folder)
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if (set(snap["delta"]) != expected or snap["recipe"] != cfg["arms"][snap["arm"]]
            or snap["parent"] != cfg["initial"][snap["recipe"]["encoder"]]):
        raise ValueError("Incomplete weights or mismatched recipe")
    model.load_state_dict(model.state_dict() | snap["delta"])
    return model.to(device).eval()


@torch.inference_mode()
def estimate(model, clips, center, scale, batch):
    model.eval()
    order = np.argsort(clips.ticks)
    output = []
    for i in range(0, len(order), batch):
        x, valid, _, _ = clips.batch(order[i:i + batch])
        output.append(model(x, valid) * scale + center)
    return torch.cat(output).cpu().numpy()[np.argsort(order)]


def checkpoint(arm, cfg, model, center, scale, epoch):
    spec = cfg["arms"][arm]
    return {
        "arm": arm, "recipe": spec, "parent": cfg["initial"][spec["encoder"]], "epoch": epoch,
        "delta": {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
        "center": center.cpu(), "scale": scale.cpu(),
    }


def fit(arm, cfg, train, dev, folder, out):
    if (folder / (cfg["arms"][arm]["encoder"] + ".pt")).resolve() == (out / (arm + ".pt")).resolve():
        raise ValueError("Checkpoint would replace parent")
    settings = cfg["train"]
    device = train.y.device
    cuda = device.type == "cuda"
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    model = load_parent(arm, cfg, folder).to(device)
    blocks, head = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (blocks if name.startswith("body.layers.") else head).append(param)
    depth = len(model.body.layers) if isinstance(model, PodcastModel) else 0
    groups = [{"params": params, "base": lr} for params, lr in
              ((blocks, settings["lr"]), (head, settings["pool_lr"])) if params]
    opt = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])
    center = train.y.mean(0)
    scale = train.y.std(0).clamp_min(1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=1024)
    n = math.ceil(len(train.groups) / settings["batch"]) * settings["epochs"]
    start, best, step = time.perf_counter(), -math.inf, 0
    curve = []
    sizing = {"layers": depth, "parameters": sum(p.numel() for p in model.parameters()),
              "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    print(arm, sizing, flush=True)
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        costs = []
        for ids in pair_batches(train.groups, train.ticks, settings["batch"], settings["sort_block_batches"], rng):
            step += 1
            ratio = step / n
            schedule = min(1, ratio / settings["warmup"]) * (0.1 + 0.9 * math.cos(math.pi * ratio / 2) ** 2)
            for group in opt.param_groups:
                group["lr"] = group["base"] * schedule
            x, valid, y, label = train.batch(ids)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda, dtype=torch.float16):
                estimate_y = model(x, valid)
            loss, terms = objective(estimate_y, (y - center) / scale, label, settings["objective"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_norm"])
            scaler.step(opt)
            scaler.update()
            costs.append(terms.detach())
        pred = estimate(model, dev, center, scale, settings["batch"])
        values = metrics(dev.values, pred, dev.groups, cfg["evaluation"]["min_examples"])
        loss_terms = torch.stack(costs).mean(0).tolist()
        if not np.isfinite(loss_terms).all():
            raise ValueError("Non-finite training loss")
        curve.append({"epoch": epoch, "step": step, "costs": loss_terms, "dev": values,
                      "elapsed": time.perf_counter() - start})
        print(arm, epoch, step, round(values["score"], 5), round(curve[-1]["elapsed"], 1), flush=True)
        if values["score"] > best:
            best = values["score"]
            torch.save(checkpoint(arm, cfg, model, center, scale, epoch), out / f"{arm}.pt")
            np.savez(out / f"{arm}_dev.npz", pred=pred)
    if step != n:
        raise ValueError("Lost training batch")
    return {**sizing, "curve": curve, "best": best, "total_steps": n}


def run(source, out, job, arms):
    manifest = json.loads((source / "request.json").read_bytes())
    if manifest["job"] != job or arms != manifest["arms"] or len(set(arms)) != len(arms):
        raise ValueError("Mismatched run")
    for name, expected in manifest["files"].items():
        if sha(source / name) != expected:
            raise ValueError(f"Changed input {name}")
    cfg = json.loads((source / "nv_growth.json").read_bytes())
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires the scheduled GPU")
    out.mkdir(exist_ok=True, parents=True)
    train, dev = training_data(manifest["data"], source, "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in arms:
        torch.cuda.reset_peak_memory_stats()
        report = fit(name, cfg, train, dev, source, out)
        snap = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
        reloaded = restore(snap, cfg, source, "cuda")
        pred = estimate(reloaded, dev, snap["center"].cuda(), snap["scale"].cuda(), cfg["train"]["batch"])
        with np.load(out / f"{name}_dev.npz") as z:
            err = float(np.max(np.abs(z["pred"] - pred)))
        if not err < 1e-5:
            raise ValueError("Checkpoint validation failed")
        report.update(request=sha(source / "request.json"), epoch=snap["epoch"], reload_error=err,
                      peak_bytes=torch.cuda.max_memory_allocated(), device=torch.cuda.get_device_name())
        del reloaded
        (out / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    outputs = {path.name: sha(path) for path in out.iterdir() if path.is_file() and path.name != "complete.json"}
    (out / "complete.json").write_text(json.dumps({"job": job, "outputs": outputs}, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    cli.add_argument("--arms", nargs="+", required=True)
    opts = cli.parse_args()
    run(Path("/content"), Path("/content/results"), opts.job, opts.arms)
