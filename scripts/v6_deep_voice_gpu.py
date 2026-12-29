from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import deep_voice as deep
from adaptive_s2s import gated_wave as wave
from scripts.v6_chunk_gpu import batch, buckets, digest, occlude, rate, read_pack

ARMS = ("pair", "acted", "aligned")
GEOMETRY = wave.Geometry(taps=(8, 16, 20, 24))
ASSETS = {
    "plan.json",
    "orders.npz",
    "prefix.pt",
    "v6_deep_voice_gpu.py",
    "adaptive_s2s/gated_wave.py",
    "adaptive_s2s/deep_voice.py",
    "adaptive_s2s/chunk_teacher.py",
    "scripts/v6_chunk_gpu.py",
}


def validate(samples, cfg, schedule):
    size = len(samples)
    if (
        size < 4
        or size % 2
        or any(
            x.ndim != 2 or len(x) % 4 or not 4 <= len(x) <= 256 or x.shape[1] != samples[0].shape[1]
            for x in samples
        )
    ):
        raise ValueError("Unaligned speech frames")
    if tuple(cfg["arms"]) != ARMS or cfg["batch"] != cfg["pair_batches"] * 2 or cfg["epochs"] <= 0:
        raise ValueError("Unexpected comparisons")
    if sorted(schedule) != ["labels", "order", "widths"] or any(
        t.dtype != np.int64 for t in schedule.values()
    ):
        raise ValueError("Unrecognized training payload")
    y, widths, orders = (schedule[k] for k in ("labels", "widths", "order"))
    if (
        widths.shape != (size,)
        or y.shape != (size,)
        or not np.isin(widths, [6, 8]).all()
        or not ((0 <= y) & (y < widths)).all()
    ):
        raise ValueError("Invalid label inventory")
    if (
        orders.shape != (cfg["epochs"], size // 2, 2)
        or not (np.sort(orders.reshape(-1, size), axis=-1) == np.arange(size)).all()
    ):
        raise ValueError("Changed epoch coverage")
    i, j = orders[:, :-1, 0], orders[:, :-1, 1]
    if (y[i] == y[j]).any() or (widths[i] != widths[j]).any():
        raise ValueError("Pair fails class or corpus match")


def batches(order, lengths, cfg, epoch):
    pairs = order[:-1]
    limits = lengths[pairs].max(1)
    packed = buckets(limits, cfg["pair_batches"], cfg["seed"] + epoch)
    return [(pairs[g].reshape(-1), True) for g in packed] + [(order[-1], False)]


def fingerprint(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def updates(model):
    return {k: t.detach().cpu().clone() for k, t in model.named_parameters() if t.requires_grad}


class Experiment:
    def __init__(self, name, model, tail, cfg):
        device = next(tail.parameters()).device
        self.amp = device.type == "cuda"
        self.name = name
        self.model = model
        self.tail = tail.train()
        self.head = deep.Head(model.shape.width).to(device) if name != "aligned" else None
        self.params = [p for p in tail.parameters() if p.requires_grad]
        groups = [{"params": list(self.params), "lr": cfg["lr"]}]
        self.report = {
            "initial": fingerprint(updates(model)),
            "parameters": sum(p.numel() for p in self.params),
            "head": 0,
            "updates": 0,
            "backoffs": 0,
            "examples": 0,
            "paired_groups": 0,
            "loss": [],
            "matching": [],
            "supervised": [],
        }
        if self.head is not None:
            self.report["head"] = sum(p.numel() for p in self.head.parameters())
            self.report["head_initial"] = fingerprint(self.head.state_dict())
            groups.append({"params": list(self.head.parameters()), "lr": cfg["head_lr"]})
            self.params.extend(self.head.parameters())
        self.optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp, init_scale=cfg["amp_scale"])
        self.running = np.zeros(3)
        self.exposure = hashlib.sha256()

    def step(self, x, attention, n, reference, y, widths, ids, paired, cfg, total):
        lr = rate(self.report["updates"] + 1, total, cfg)
        self.optimizer.param_groups[0]["lr"] = lr
        if self.head is not None:
            self.optimizer.param_groups[1]["lr"] = cfg["head_lr"] * lr / cfg["lr"]
        for attempt in range(5):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(x.device.type, enabled=self.amp, dtype=torch.float16):
                pred = self.tail(x, attention)
            base = deep.match(pred, reference, n)
            if self.head is None:
                supervised = base.new_zeros(())
            else:
                scores = self.head(pred[-1].float(), n)
                supervised = deep.classify(scores, y, widths, paired and self.name == "pair")
            loss = base + cfg["loss"]["supervision"] * supervised
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite speech objective")
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if any(p.grad is None for p in self.params):
                raise ValueError("Missing upper-layer gradients")
            g = torch.nn.utils.clip_grad_norm_(self.params, cfg["grad_clip"])
            if torch.isfinite(g):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                break
            if not self.amp or attempt == 4:
                raise FloatingPointError("Nonfinite speech gradients")
            self.scaler.update(new_scale=self.scaler.get_scale() / 2)
            self.report["backoffs"] += 1
        self.report["examples"] += len(ids)
        self.report["updates"] += 1
        self.report["paired_groups"] += len(ids) // 2 if paired else 0
        self.exposure.update(ids.tobytes())
        self.running += torch.stack([loss, base, supervised]).detach().cpu().numpy().astype(
            np.float64
        ) * len(ids)

    def finish(self, count):
        for key, val in zip(("loss", "matching", "supervised"), self.running / count, strict=True):
            self.report[key].append(float(val))
        self.running.fill(0)
        self.report["exposure"] = self.exposure.hexdigest()


def fit(teacher, base, samples, cfg, plan):
    start = time.monotonic()
    validate(samples, cfg, plan)
    device = next(teacher.parameters()).device
    amp = device.type == "cuda"
    cut = teacher.shape.taps[-3]
    runs = {}
    for name in cfg["arms"]:
        torch.manual_seed(cfg["seed"])
        model = deep.extend(teacher, base, cut)
        low, tail = deep.split(model, cut)
        runs[name] = Experiment(name, model, tail, cfg)
    if (
        len({a.report["initial"] for a in runs.values()}) != 1
        or runs["pair"].report["head_initial"] != runs["acted"].report["head_initial"]
    ):
        raise ValueError("Different initialization")
    torch.manual_seed(cfg["seed"] + 1024)
    lengths = np.array(list(map(len, samples)))
    labels = torch.from_numpy(plan["labels"])
    widths = torch.from_numpy(plan["widths"])
    total = cfg["epochs"] * (1 + math.ceil((len(samples) - 2) / cfg["batch"]))
    for epoch, order in enumerate(plan["order"]):
        for selected, matched in batches(order, lengths, cfg, epoch):
            x, n = batch(samples, selected, device)
            noisy = occlude(x, cfg["mask"])
            y = labels[selected].to(device)
            spaces = widths[selected].to(device)
            with torch.no_grad(), torch.autocast(device.type, enabled=amp, dtype=torch.float16):
                target = teacher(x, n)[-2:]
                mid = low(noisy, n)[-1]
                layout = deep.attention(low, mid, n)
            for trial in runs.values():
                trial.step(mid, layout, n, target, y, spaces, selected, matched, cfg, total)
        for trial in runs.values():
            trial.finish(len(samples))
        print(
            "epoch",
            epoch + 1,
            [round(t.report["loss"][-1], 6) for t in runs.values()],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    if any(p.grad is not None for p in (*teacher.parameters(), *low.parameters())):
        raise ValueError("Unexpected teacher or prefix gradients")
    outputs = {}
    for name, trial in runs.items():
        info = trial.report
        if info["updates"] != total or info["examples"] != cfg["epochs"] * len(samples):
            raise ValueError("Partial adaptation")
        outputs[name] = updates(trial.model)
        info["final"] = fingerprint(outputs[name])
    return outputs, {name: r.report for name, r in runs.items()}


def pretrained(plan):
    from huggingface_hub import hf_hub_download

    base = plan["base"]
    path = Path(
        hf_hub_download(
            repo_id=base["repo"], filename=base["filename"], revision=base["revision"], token=False
        )
    )
    if path.stat().st_size != base["bytes"] or digest(path) != base["sha"]:
        raise ValueError("Different WavLM base")
    params = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return wave.GatedContext.from_ssl(params, GEOMETRY)


@torch.inference_mode()
def seal(out, teacher, base, samples, payload):
    checks = {}
    device = next(teacher.parameters()).device
    x, n = batch(samples, [0, len(samples) // 2, len(samples) - 1], device)
    for tag in ARMS:
        values = payload[tag]
        if not values or any(
            t.dtype != torch.float32 or not t.isfinite().all() for t in values.values()
        ):
            raise ValueError("Nonfinite or missing layers")
        net = deep.extend(teacher, base, teacher.shape.taps[-3])
        wave.load_adaptation(net, values)
        expected = net.eval()(x, n)
        del net
        path = out / f"{tag}.pt"
        with path.open("xb") as f:
            torch.save(values, f)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        fresh = deep.extend(teacher, base, teacher.shape.taps[-3])
        wave.load_adaptation(fresh, loaded)
        actual = fresh.eval()(x, n)
        if not all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True)):
            raise ValueError("Failed reload reproduction")
        checks[tag] = {"sha": digest(path), "replay": "all_taps_equal"}
    return checks


def read(root, job):
    spec = json.loads((root / "request.json").read_bytes())
    names = spec["shards"]
    files = spec["files"]
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or spec["job"] != job
        or spec["n"] != 5778
        or spec["frames"] != 779792
        or names != [f"features_{i:03}.npz" for i in range(48)]
        or set(files) != ASSETS | set(names)
        or digest(Path(__file__)) != files["v6_deep_voice_gpu.py"]
        or any(digest(root / k) != v for k, v in files.items())
    ):
        raise ValueError("Unexpected training manifest")
    plan = json.loads((root / "plan.json").read_bytes())
    samples = [x for name in names for x in read_pack(root / name)]
    if len(samples) != spec["n"] or sum(map(len, samples)) != spec["frames"]:
        raise ValueError("Partial training pack")
    with np.load(root / "orders.npz", allow_pickle=False) as z:
        study = dict(z)
    validate(samples, plan["training"], study)
    base = torch.load(root / "prefix.pt", map_location="cpu", weights_only=True)
    return plan, base, samples, study


def run(root, job):
    started = time.monotonic()
    out = root / "results"
    out.mkdir(exist_ok=True)
    device = torch.cuda.get_device_name()
    if "T4" not in device.split() or any(out.iterdir()):
        raise ValueError("Require a fresh T4 job")
    plan, base, samples, schedule = read(root, job)
    print("verified", job, device, len(samples), sum(map(len, samples)), flush=True)
    teacher = pretrained(plan).cuda()
    base = {k: t.to("cuda") for k, t in base.items()}
    print("ready", plan["base"]["sha"], flush=True)
    payload, info = fit(teacher, base, samples, plan["training"], schedule)
    checks = seal(out, teacher, base, samples, payload)
    result = {
        "job": job,
        "request": digest(root / "request.json"),
        "reproduced": checks,
        "device": device,
        "peak": torch.cuda.max_memory_allocated(),
        "torch": str(torch.__version__),
        "training": info,
        "seconds": time.monotonic() - started,
    }
    with (out / "receipt.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print("sealed", job, round(result["seconds"], 1), result["peak"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    run(Path.cwd(), cli.parse_args().job)
