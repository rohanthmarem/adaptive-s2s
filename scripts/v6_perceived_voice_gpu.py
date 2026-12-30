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
from torch.nn.functional import one_hot

from adaptive_s2s import deep_voice as deep
from adaptive_s2s import gated_wave as wave
from adaptive_s2s import perceived_voice as voice
from scripts import v6_deep_voice_gpu as old
from scripts.v6_chunk_gpu import batch, digest, occlude, rate, read_pack

ARMS = ("contrast", "individual", "assigned", "scrambled")
PROGRAM = "v6_perceived_voice_gpu.py"
ASSETS = old.ASSETS - {"v6_deep_voice_gpu.py"} | {
    PROGRAM,
    "scripts/v6_deep_voice_gpu.py",
    "adaptive_s2s/perceived_voice.py",
}
PLAN_SHA = "2c3c99a3b98bdc27ce366d095c2c4fda50d960b982c90605c9cead62906c19b8"
MIX = {"contrast": 0.35, "individual": 0.0, "assigned": 0.35, "scrambled": 0.35}


def validate(samples, cfg, packet):
    n = len(samples)
    if (
        tuple(cfg["arms"]) != ARMS
        or cfg["loss"]["mix"] != MIX
        or cfg["loss"]["supervision"] != 0.35
    ):
        raise ValueError("Perceptual objectives changed")
    if set(packet) != {"labels", "order", "widths", "votes", "scramble"}:
        raise ValueError("Training accepts only anonymous orders and normalized votes")
    old.validate(
        samples,
        cfg | {"arms": old.ARMS},
        {k: packet[k] for k in ("labels", "widths", "order")},
    )
    widths, votes, swap = (packet[k] for k in ("widths", "votes", "scramble"))
    if (
        votes.shape != (n, 8)
        or votes.dtype != np.float32
        or not np.isfinite(votes).all()
        or (votes < 0).any()
        or not np.allclose(votes.sum(1), 1, atol=2e-7, rtol=0)
        or votes[widths == 6, 6:].any()
        or swap.shape != (n,)
        or swap.dtype != np.int64
        or not np.array_equal(np.sort(swap), np.arange(n))
        or (swap == np.arange(n)).any()
        or not np.array_equal(widths[swap], widths)
    ):
        raise ValueError("Invalid exposure or perceived targets")


def targets(packet):
    y = torch.from_numpy(packet["votes"])
    return {
        "contrast": y,
        "individual": y,
        "assigned": one_hot(torch.from_numpy(packet["labels"]), num_classes=8).float(),
        "scrambled": y[packet["scramble"]],
    }


class Trial:
    def __init__(self, model, tail, cfg, mix):
        self.model = model
        self.tail = tail.train()
        self.mix = mix
        device = next(tail.parameters()).device
        self.cuda = device.type == "cuda"
        self.readout = voice.Readout(model.shape.width).to(device)
        trunk = [p for p in tail.parameters() if p.requires_grad]
        heads = list(self.readout.parameters())
        self.params = trunk + heads
        self.optimizer = torch.optim.AdamW(
            [
                {"params": trunk, "lr": cfg["lr"]},
                {"params": heads, "lr": cfg["head_lr"]},
            ],
            weight_decay=cfg["weight_decay"],
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.cuda, init_scale=cfg["amp_scale"]
        )
        self.running = np.zeros(3)
        self.exposure = hashlib.sha256()
        self.report = {
            "initial": old.fingerprint(old.updates(model)),
            "head_initial": old.fingerprint(self.readout.state_dict()),
            "parameters": sum(p.numel() for p in trunk),
            "head": sum(p.numel() for p in heads),
            "updates": 0,
            "examples": 0,
            "paired_groups": 0,
            "backoffs": 0,
            "loss": [],
            "matching": [],
            "supervised": [],
        }

    def step(self, mid, layout, n, reference, y, widths, ids, paired, cfg, total):
        lr = rate(self.report["updates"] + 1, total, cfg)
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.param_groups[1]["lr"] = lr * cfg["head_lr"] / cfg["lr"]
        for attempt in range(5):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                mid.device.type, enabled=self.cuda, dtype=torch.float16
            ):
                states = self.tail(mid, layout)
            base = deep.match(states, reference, n)
            supervised = voice.objective(
                self.readout(states, n), y, widths, paired, self.mix
            )
            loss = base + cfg["loss"]["supervision"] * supervised
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite perceptual training loss")
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if any(p.grad is None for p in self.params):
                raise ValueError("Missing perceptual training gradient")
            norm = torch.nn.utils.clip_grad_norm_(self.params, cfg["grad_clip"])
            if torch.isfinite(norm):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                break
            if not self.cuda or attempt == 4:
                raise FloatingPointError("Nonfinite perceptual training gradient")
            self.scaler.update(new_scale=self.scaler.get_scale() / 2)
            self.report["backoffs"] += 1
        self.report["examples"] += len(ids)
        self.report["updates"] += 1
        self.report["paired_groups"] += len(ids) // 2 if paired else 0
        self.exposure.update(ids.tobytes())
        self.running += torch.stack(
            [loss, base, supervised]
        ).detach().cpu().numpy().astype(np.float64) * len(ids)

    def finish(self, count):
        for k, v in zip(
            ("loss", "matching", "supervised"), self.running / count, strict=True
        ):
            self.report[k].append(float(v))
        self.running.fill(0)
        self.report["exposure"] = self.exposure.hexdigest()


def fit(teacher, base, samples, cfg, packet):
    validate(samples, cfg, packet)
    start = time.monotonic()
    cut = teacher.shape.taps[-3]
    device = next(teacher.parameters()).device
    trials = {}
    labels = targets(packet)
    widths = torch.from_numpy(packet["widths"])
    for name in ARMS:
        torch.manual_seed(cfg["seed"])
        model = deep.extend(teacher, base, cut)
        low, tail = deep.split(model, cut)
        trials[name] = Trial(model, tail, cfg, cfg["loss"]["mix"][name])
    if any(
        len({t.report[key] for t in trials.values()}) != 1
        for key in ("initial", "head_initial")
    ):
        raise ValueError("Unequal starting parameters")
    lengths = np.array(list(map(len, samples)))
    total = cfg["epochs"] * (math.ceil((len(samples) - 2) / cfg["batch"]) + 1)
    torch.manual_seed(cfg["seed"] + 1024)
    for epoch, order in enumerate(packet["order"]):
        for ids, paired in old.batches(order, lengths, cfg, epoch):
            x, n = batch(samples, ids, device)
            noisy = occlude(x, cfg["mask"])
            spaces = widths[ids].to(device)
            with (
                torch.no_grad(),
                torch.autocast(
                    device.type, enabled=device.type == "cuda", dtype=torch.float16
                ),
            ):
                reference = teacher(x, n)[-2:]
                mid = low(noisy, n)[-1]
                layout = deep.attention(low, mid, n)
            for name, trial in trials.items():
                trial.step(
                    mid,
                    layout,
                    n,
                    reference,
                    labels[name][ids].to(device),
                    spaces,
                    ids,
                    paired,
                    cfg,
                    total,
                )
        for trial in trials.values():
            trial.finish(len(samples))
        print(
            "epoch",
            epoch + 1,
            [round(t.report["loss"][-1], 6) for t in trials.values()],
            round(time.monotonic() - start, 2),
            flush=True,
        )
    if any(p.grad is not None for p in (*teacher.parameters(), *low.parameters())):
        raise ValueError("Frozen reference updated")
    outputs = {}
    for name, t in trials.items():
        if (
            t.report["updates"] != total
            or t.report["examples"] != len(samples) * cfg["epochs"]
        ):
            raise ValueError("Partial training")
        outputs[name] = old.updates(t.model)
        t.report["final"] = old.fingerprint(outputs[name])
    return outputs, {k: t.report for k, t in trials.items()}


@torch.inference_mode()
def seal(out, teacher, base, samples, payload):
    if set(payload) != set(ARMS):
        raise ValueError("Missing paired training control")
    device = next(teacher.parameters()).device
    x, n = batch(samples, [0, len(samples) // 2, len(samples) - 1], device)

    def replay(values):
        net = deep.extend(teacher, base, teacher.shape.taps[-3])
        wave.load_adaptation(net, values)
        return net.eval()(x, n)

    checks = {}
    for name, params in payload.items():
        if not params or any(
            t.dtype != torch.float32 or not t.isfinite().all() for t in params.values()
        ):
            raise ValueError("Unusable final weights")
        expected = replay(params)
        path = out / f"{name}.pt"
        with path.open("xb") as stream:
            torch.save(params, stream)
        result = replay(torch.load(path, map_location="cpu", weights_only=True))
        if not all(torch.equal(a, b) for a, b in zip(expected, result, strict=True)):
            raise ValueError("Reload changed causal states")
        checks[name] = {"sha": digest(path), "replay": "all_taps_equal"}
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
        or digest(Path(__file__)) != files[PROGRAM]
        or files["plan.json"] != PLAN_SHA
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
    teacher = old.pretrained(plan).cuda()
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
