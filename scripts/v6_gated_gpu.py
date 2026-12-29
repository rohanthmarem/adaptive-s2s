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

from adaptive_s2s import gated_wave as wave
from scripts.v6_chunk_gpu import batch, buckets, digest, occlude, rate, read_pack

ASSETS = {
    "v6_gated_gpu.py",
    "plan.json",
    "adaptive_s2s/chunk_teacher.py",
    "adaptive_s2s/gated_wave.py",
    "scripts/v6_chunk_gpu.py",
}


def density(lengths, count):
    return (torch.arange(count, device=lengths.device) < lengths[:, None]).float() / lengths[
        :, None
    ]


def risk(student, teacher, lengths, cfg):
    if len(student) != 4 or len(teacher) != 4:
        raise ValueError("Expected four teacher and student taps")
    weight = density(lengths, student[0].shape[1])
    terms = []
    for x, y, local, global_ in zip(
        student, teacher, cfg["weights"], cfg["pool_weights"], strict=True
    ):
        x = x.float()
        y = y.float()
        sample = (1 - F.cosine_similarity(x, y, dim=-1)) * weight
        means = [(v * weight[:, :, None]).sum(1) for v in (x, y)]
        pooled = 1 - F.cosine_similarity(*means, dim=-1)
        terms.append(local * sample.sum(1) + global_ * pooled)
    return sum(terms).mean()


def positions(model, x, lengths):
    n = x.shape[1]
    invalid = torch.arange(n, device=x.device)[None] >= lengths[:, None]
    with torch.no_grad():
        h = model.project(model.norm(x)).masked_fill(invalid[:, :, None], 0)
    pad = model.shape.kernel // 2
    window = F.pad(h.transpose(1, 2), (pad, 0 if model.causal else pad))
    y = F.gelu(model.position(window)[..., :n].transpose(1, 2))
    return y.masked_fill(invalid[:, :, None], 0)


def position_mse(x, y, n):
    error = (x.float() - y.float()).square().mean(-1)
    return (error * density(n, x.shape[1])).sum(1).mean()


def train_phase(model, teacher, samples, settings, preliminary):
    device = next(teacher.parameters()).device
    amp = device.type == "cuda"
    if preliminary:
        params = list(model.position.parameters())
        cfg = {**settings, "epochs": settings["position_epochs"], "lr": settings["position_lr"]}
        seed = cfg["seed"] - 1
        loss_function = position_mse
        forward = positions
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        cfg = settings
        seed = cfg["seed"]

        def loss_function(x, y, n):
            return risk(x, y, n, cfg)

        def forward(net, x, n):
            return net(x, n)

    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=cfg["amp_scale"])
    total = math.ceil(len(samples) / cfg["batch"]) * cfg["epochs"]
    lengths = np.array(list(map(len, samples)))
    info = {"updates": 0, "examples": 0, "loss": [], "backoffs": 0}
    started = time.monotonic()
    for epoch in range(cfg["epochs"]):
        running = 0.0
        for rows in buckets(lengths, cfg["batch"], seed + epoch):
            x, n = batch(samples, rows, device)
            noisy = x if preliminary else occlude(x, cfg["mask"])
            with torch.no_grad(), torch.autocast(device.type, enabled=amp, dtype=torch.float16):
                targets = forward(teacher, x, n)
            optimizer.param_groups[0]["lr"] = rate(info["updates"] + 1, total, cfg)
            for attempt in range(5):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
                    outputs = forward(model, noisy, n)
                loss = loss_function(outputs, targets, n)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Invalid WavLM distillation loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if any(p.grad is None for p in params):
                    raise ValueError("Missing WavLM projection gradient")
                norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
                if torch.isfinite(norm):
                    scaler.step(optimizer)
                    scaler.update()
                    break
                if not amp or attempt == 4:
                    raise FloatingPointError("Nonfinite WavLM gradient")
                scaler.update(new_scale=scaler.get_scale() / 2)
                info["backoffs"] += 1
            info["updates"] += 1
            info["examples"] += len(rows)
            running += float(loss.detach()) * len(rows)
        info["loss"].append(running / len(samples))
        print(
            "position" if preliminary else "context",
            epoch + 1,
            info["updates"],
            round(info["loss"][-1], 7),
            info["backoffs"],
            round(time.monotonic() - started, 1),
            flush=True,
        )
    if info["updates"] != total or info["examples"] != len(samples) * cfg["epochs"]:
        raise ValueError("Partial distillation")
    return info


def fit(teacher, samples, cfg):
    torch.manual_seed(cfg["seed"])
    model = wave.convert(teacher).train()
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stage = train_phase(model, teacher, samples, cfg, True)
    full = train_phase(model, teacher, samples, cfg, False)
    return model.eval(), {"position": stage, "full": full, "parameters": total}


def weights(model):
    return {
        name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad
    }


def read(root, job):
    spec = json.loads((root / "request.json").read_bytes())
    files = spec["files"]
    names = spec["shards"]
    allowed = ASSETS
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or spec["job"] != job
        or not names
        or spec["n"] != 5778
        or spec["frames"] != 779792
        or names != [f"features_{i:03}.npz" for i in range(len(names))]
        or set(files) != allowed | set(names)
        or digest(Path(__file__)) != files["v6_gated_gpu.py"]
    ):
        raise ValueError("Unexpected acoustic training bundle")
    if any(digest(root / k) != v for k, v in files.items()):
        raise ValueError("Acoustic bundle changed after launch")
    plan = json.loads((root / "plan.json").read_bytes())
    samples = [x for name in names for x in read_pack(root / name)]
    if len(samples) != spec["n"] or sum(map(len, samples)) != spec["frames"]:
        raise ValueError("Partial acoustic training data")
    return plan, samples, spec


def pretrained(plan):
    from huggingface_hub import hf_hub_download

    base = plan["base"]
    path = Path(
        hf_hub_download(
            repo_id=base["repo"], filename=base["filename"], revision=base["revision"], token=False
        )
    )
    if path.stat().st_size != base["bytes"] or digest(path) != base["sha"]:
        raise ValueError("Acoustic checkpoint is incompatible")
    params = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return wave.GatedContext.from_ssl(params)


@torch.inference_mode()
def replay(path, teacher, model, samples):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    device = next(model.parameters()).device
    reader = wave.convert(teacher)
    wave.load_adaptation(reader, saved)
    reader = reader.eval().to(device)
    x, n = batch(samples, [0, len(samples) // 2, len(samples) - 1], device)
    expected = model(x, n)
    actual = reader(x, n)
    if not all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True)):
        raise ValueError("Changed states after reloading the adapter")


def run(root, job):
    start = time.monotonic()
    plan, samples, spec = read(root, job)
    out = root / "results"
    out.mkdir(exist_ok=True)
    device = torch.cuda.get_device_name()
    if "T4" not in device.split() or any(out.iterdir()):
        raise ValueError("Expected a fresh private T4 output directory")
    print("verified", job, device, spec["n"], spec["frames"], flush=True)
    teacher = pretrained(plan).cuda()
    print("ready", plan["base"]["sha"], flush=True)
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
