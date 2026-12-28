import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s.chunk_teacher import OfflineContext, convert, load_adaptation


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_pack(path):
    with np.load(path, allow_pickle=False) as fields:
        if sorted(fields.files) != ["frames", "lengths"]:
            raise ValueError("Only lengths and convolution frames are permitted")
        h, n = fields["frames"], fields["lengths"]
    if (
        n.ndim != 1
        or n.dtype != np.int64
        or not n.size
        or n.min() < 4
        or n.max() > 256
        or (n % 4).any()
    ):
        raise ValueError("Invalid tick or recording lengths")
    if h.shape != (int(n.sum()), 512) or h.dtype != np.float16 or not np.isfinite(h).all():
        raise ValueError("Unverified speech feature pack")
    return torch.from_numpy(h).split(n.tolist())


def batch(samples, indices, device):
    values = [samples[i] for i in indices]
    x = torch.nn.utils.rnn.pad_sequence(values, batch_first=True)
    n = torch.tensor([len(h) for h in values], device=device)
    return x.to(device=device, dtype=torch.float32), n


def buckets(lengths, size, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    width = 20 * size
    groups = []
    for start in range(0, len(order), width):
        bucket = order[start : start + width]
        indices = bucket[np.argsort(lengths[bucket], kind="stable")]
        groups.extend(indices[i : i + size] for i in range(0, len(indices), size))
    return [groups[i] for i in rng.permutation(len(groups))]


def occlude(x, fraction):
    n, t, d = x.shape
    hide = torch.rand(n, t // 4, 1, 1, device=x.device) < fraction
    hide[:, 0] = False
    return x.reshape(n, t // 4, 4, d).masked_fill(hide, 0).reshape(n, t, d)


def risk(student, teacher, lengths, terms):
    valid = torch.arange(student[0].shape[1], device=lengths.device) < lengths[:, None]
    density = valid.float() / lengths[:, None]
    total = 0
    for index, (x, y) in enumerate(zip(student, teacher, strict=True)):
        tag = ("fourth", "eighth", "final")[index]
        loss = 1 - F.cosine_similarity(x.float(), y.float(), dim=-1)
        total = total + terms[tag] * (loss * density).sum(1)

    def mean(t):
        return (t.float() * density.unsqueeze(-1)).sum(1)

    pooled = 1 - F.cosine_similarity(mean(student[-1]), mean(teacher[-1]), dim=-1)
    return (total + terms["utterance_final_mean"] * pooled).mean()


def rate(step, total, cfg):
    warm = max(1, int(total * cfg["warmup_fraction"]))
    if step <= warm:
        return cfg["lr"] * step / warm
    scale = (1 + math.cos(math.pi * (step - warm) / (total - warm))) / 2
    floor = cfg["min_fraction"]
    return cfg["lr"] * (floor + (1 - floor) * scale)


def fit(teacher, samples, cfg):
    torch.manual_seed(cfg["seed"])
    device = next(teacher.parameters()).device
    amp = device.type == "cuda"
    model = convert(teacher).to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=64)
    total = math.ceil(len(samples) / cfg["batch"]) * cfg["epochs"]
    lengths = np.array(list(map(len, samples)))
    info = {
        "updates": 0,
        "examples": 0,
        "loss": [],
        "backoffs": 0,
        "parameters": sum(p.numel() for p in params),
    }
    for epoch in range(cfg["epochs"]):
        running = 0.0
        for indices in buckets(lengths, cfg["batch"], cfg["seed"] + epoch):
            x, n = batch(samples, indices, device)
            noisy = occlude(x, 0.1)
            with torch.no_grad(), torch.autocast(device.type, enabled=amp, dtype=torch.float16):
                targets = teacher(x, n)
            opt.param_groups[0]["lr"] = rate(info["updates"] + 1, total, cfg)
            for attempt in range(5):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
                    states = model(noisy, n)
                loss = risk(states, targets, n, cfg["terms"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite acoustic representation loss")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if any(p.grad is None for p in params):
                    raise ValueError("Incomplete gradient coverage")
                norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
                if torch.isfinite(norm):
                    scaler.step(opt)
                    scaler.update()
                    break
                if not amp or attempt == 4:
                    raise FloatingPointError("Acoustic gradient overflow")
                scaler.update(new_scale=scaler.get_scale() / 2)
                info["backoffs"] += 1
            info["updates"] += 1
            info["examples"] += len(indices)
            running += loss.detach().item() * len(indices)
        info["loss"].append(running / len(samples))
        print(
            "epoch",
            epoch + 1,
            "updates",
            info["updates"],
            "risk",
            round(info["loss"][-1], 7),
            flush=True,
        )
    if info["updates"] != total or info["examples"] != len(samples) * cfg["epochs"]:
        raise ValueError("Missed sentences or skipped steps")
    return model.eval(), info


def read(root, job):
    spec = json.loads((root / "request.json").read_bytes())
    files = spec["files"]
    names = spec["shards"]
    allowed = {"plan.json", "v6_chunk_gpu.py", "adaptive_s2s/chunk_teacher.py"}
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or spec["job"] != job
        or not names
        or names != [f"features_{i:03}.npz" for i in range(len(names))]
        or set(files) != allowed | set(names)
        or digest(Path(__file__)) != files["v6_chunk_gpu.py"]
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
    return OfflineContext.from_ssl(params["model"])


@torch.inference_mode()
def replay(path, teacher, model, samples):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    device = next(model.parameters()).device
    reader = convert(teacher)
    load_adaptation(reader, saved)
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
    model, info = fit(teacher, samples, plan["adapt"])
    path = out / "adapter.pt"
    values = model.adaptation()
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
