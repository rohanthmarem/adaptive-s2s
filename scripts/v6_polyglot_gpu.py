from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s import polyglot as poly
from adaptive_s2s.chunk_teacher import load_adaptation
from adaptive_s2s.polyglot_mel import unpack
from scripts.v6_chunk_gpu import buckets, digest

ASSETS = {
    "plan.json",
    "v6_polyglot_gpu.py",
    "adaptive_s2s/chunk_teacher.py",
    "adaptive_s2s/polyglot.py",
    "adaptive_s2s/polyglot_mel.py",
    "scripts/v6_chunk_gpu.py",
}


def layout(request, job):
    parts = request["shards"]
    files = request["files"]
    if (
        set(request) != {"files", "job", "shards", "rows", "ticks"}
        or not re.fullmatch("[0-9a-f]{32}", job)
        or request["job"] != job
        or request["rows"] != 5778
        or request["ticks"] != 194948
        or not parts
        or parts != [f"mel_{i:03d}.npz" for i in range(len(parts))]
        or files.keys() != ASSETS | set(parts)
        or any(not re.fullmatch("[a-f0-9]{64}", h) for h in files.values())
    ):
        raise ValueError("Unexpected Whisper training bundle")


def read_pack(path):
    with np.load(path, allow_pickle=False) as z:
        if len(z.files) != 2 or "ticks" not in z.files:
            raise ValueError("Expected a single anonymous mel block")
        ticks = z["ticks"]
        samples = unpack(z, ticks)
        if ticks.max() > 64 or ticks.sum() > 16384:
            raise ValueError("Out of bounds waveform block")
        return samples


def read(root, job):
    req = json.loads((root / "request.json").read_bytes())
    layout(req, job)
    if digest(Path(__file__)) != req["files"]["v6_polyglot_gpu.py"] or any(
        digest(root / name) != h for name, h in req["files"].items()
    ):
        raise ValueError("Unexpected input digest")
    plan = json.loads((root / "plan.json").read_bytes())
    samples = [x for k in req["shards"] for x in read_pack(root / k)]
    cfg = plan["training"]
    if (
        plan["study"] != "polyglot_stream"
        or len(samples) != req["rows"]
        or sum(map(len, samples)) != 8 * req["ticks"]
        or cfg["ticks"] != req["ticks"]
        or cfg["rows"] != req["rows"]
    ):
        raise ValueError("Whisper input population changed")
    return plan, samples


def base(path, source):
    from safetensors import safe_open

    key = "model.safetensors"
    info = source["files"][key]
    if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
        raise ValueError("Whisper reference changed")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = f.keys()
        weights = {k: f.get_tensor(k) for k in keys if k.startswith("model.encoder.")}
    model = poly.Encoder.from_ssl(weights)
    if sum(p.numel() for p in model.parameters()) != source["parameters"]:
        raise ValueError("Inconsistent encoder size")
    return model


def pretrained(source):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=source["model"],
        revision=source["revision"],
        filename="model.safetensors",
        token=False,
    )
    return base(Path(path), source)


def batch(samples, rows, device):
    group = [samples[i] for i in rows]
    lengths = [len(x) // 8 for x in group]
    x = np.zeros((len(group), max(lengths) * 8, 80), dtype=np.float32)
    for i, value in enumerate(group):
        x[i, : len(value)] = value
    return torch.from_numpy(x).to(device), torch.tensor(lengths, dtype=torch.long, device=device)


def risk(student, teacher, ticks, cfg):
    counts = ticks * 4
    mask = torch.arange(student[0].size(1), device=ticks.device)[None, :] < counts[:, None]

    def mean(x):
        return x.masked_fill(~mask[..., None], 0).sum(1) / counts[:, None]

    loss = 0.0
    for prediction, reference, weight in zip(student, teacher, cfg["weight"], strict=True):
        x, y = prediction.float(), reference.float()
        per_frame = 1 - F.cosine_similarity(x, y, dim=-1)
        per_clip = per_frame.masked_fill(~mask, 0).sum(1) / counts
        pooled = 1 - F.cosine_similarity(mean(x), mean(y), dim=-1)
        loss += weight * (per_clip + cfg["pool_weight"] * pooled).mean()
    return loss


def rate(step, total, cfg):
    if not 1 <= step <= total:
        raise ValueError("Outside training schedule")
    warm = cfg["warmup_steps"]
    if step <= warm:
        return cfg["lr"] * step / warm
    cosine = (1 + math.cos(math.pi * (step - warm) / (total - warm))) / 2
    return cfg["lr"] * (cfg["lr_floor"] + (1 - cfg["lr_floor"]) * cosine)


def weights(model):
    return {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}


def fit(teacher, samples, cfg):
    if teacher.shape.rank != cfg["rank"] or len(samples) != cfg["rows"]:
        raise ValueError("Unexpected sample count or rank")
    torch.manual_seed(cfg["seed"])
    device = next(teacher.parameters()).device
    amp = device.type == "cuda"
    student = poly.convert(teacher).train()
    params = [p for p in student.parameters() if p.requires_grad]
    total = cfg["epochs"] * math.ceil(len(samples) / cfg["batch"])
    info = {
        "updates": 0,
        "examples": 0,
        "loss": [],
        "backoffs": 0,
        "parameters": sum(p.numel() for p in params),
    }
    if info["parameters"] != 18 * teacher.shape.width * teacher.shape.depth * cfg["rank"]:
        raise ValueError("Unexpected trainable Whisper projections")
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=cfg["amp_scale"])
    sizes = np.array(list(map(len, samples)))
    for epoch in range(cfg["epochs"]):
        start = time.monotonic()
        running = 0.0
        for group in buckets(sizes, cfg["batch"], cfg["seed"] + epoch):
            x, n = batch(samples, group, device)
            optimizer.param_groups[0]["lr"] = rate(info["updates"] + 1, total, cfg)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                targets = teacher(x, n)
            for attempt in range(5):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    outputs = student(x, n)
                loss = risk(outputs, targets, n, cfg)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite projection loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if any(p.grad is None for p in params):
                    raise ValueError("Missing trainable gradient")
                norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
                if torch.isfinite(norm):
                    scaler.step(optimizer)
                    scaler.update()
                    break
                if not amp or attempt == 4:
                    raise FloatingPointError("Nonfinite adapter gradient")
                scaler.update(new_scale=scaler.get_scale() / 2)
                info["backoffs"] += 1
            running += float(loss.detach()) * len(group)
            info["updates"] += 1
            info["examples"] += len(group)
        info["loss"].append(running / len(samples))
        print(
            "epoch",
            epoch + 1,
            info["updates"],
            info["loss"][-1],
            info["backoffs"],
            round(time.monotonic() - start, 2),
            flush=True,
        )
    if info["updates"] != total or info["examples"] != cfg["epochs"] * len(samples):
        raise RuntimeError("Partial distillation")
    return student.eval(), info


@torch.inference_mode()
def replay(path, teacher, model, samples):
    reader = poly.convert(teacher)
    load_adaptation(reader, torch.load(path, map_location="cpu", weights_only=True))
    reader.eval()
    x, n = batch(samples, [0, len(samples) // 2, len(samples) - 1], next(model.parameters()).device)
    expected = model(x, n)
    actual = reader(x, n)
    if not all(
        torch.isfinite(a).all() and torch.equal(a, b) for a, b in zip(actual, expected, strict=True)
    ):
        raise ValueError("Reloaded Whisper features diverged")


def run(root, job):
    start = time.monotonic()
    plan, samples = read(root, job)
    spec = plan["training"]
    out = root / "results"
    out.mkdir(exist_ok=True)
    device = torch.cuda.get_device_name()
    if "T4" not in device.split() or any(out.iterdir()):
        raise ValueError("Expected a fresh private T4 output directory")
    print("verified", job, device, spec["rows"], spec["ticks"], flush=True)
    teacher = pretrained(plan["backbone"]).cuda()
    print("ready", plan["backbone"]["files"]["model.safetensors"]["sha256"], flush=True)
    model, info = fit(teacher, samples, plan["training"])
    path = out / "adapter.pt"
    values = weights(model)
    if not all(t.isfinite().all() for t in values.values()):
        raise FloatingPointError("Nonfinite adaptation")
    with path.open("xb") as stream:
        torch.save(values, stream)
    replay(path, teacher, model, samples)
    result = {
        "job": job,
        "request": digest(root / "request.json"),
        "adapter": digest(path),
        "replay": "all_taps_equal",
        "peak": torch.cuda.max_memory_allocated(),
        "torch": str(torch.__version__),
        "device": device,
        "training": info,
        "seconds": time.monotonic() - start,
    }
    with (out / "receipt.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print("sealed", job, round(result["seconds"], 1), result["peak"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    run(Path.cwd(), cli.parse_args().job)
