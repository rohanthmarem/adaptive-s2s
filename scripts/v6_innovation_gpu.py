import argparse
import copy
import json
import math
import re
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from adaptive_s2s import innovation as iv
from adaptive_s2s.resolution_loss import Targets
from adaptive_s2s.streaming_affect import AttentivePool, EncoderConfig, StreamingAffect

if __package__:
    from scripts import v6_resolution_gpu as core
else:
    import v6_resolution_gpu as core

ARMS = ("wide_delta", "wide_level", "continued_delta", "continued_level")


class FrozenBatch(NamedTuple):
    frames: Tensor
    taps: dict[str, tuple[Tensor, ...]]


class Student(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.change = iv.ChangePath(cfg)
        self.speech = nn.Linear(cfg.width, 96)
        self.mid = nn.Linear(cfg.width, 96)
        self.pool = AttentivePool(cfg.width)
        self.final = nn.Linear(2 * cfg.width, 768)

    def forward(self, inputs, arm, generator=None):
        if generator is not None:
            raise ValueError("Randomized intervention is prohibited")
        if isinstance(inputs, FrozenBatch):
            if arm not in ARMS:
                raise ValueError("Unknown intervention")
            parent, condition = arm.split("_")
            inputs, arm = inputs.taps[parent], condition == "delta"
        h, _ = self.change(inputs, arm)
        valid = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        return Targets(self.speech(h), self.mid(h), self.final(self.pool(h, valid)))


def new_student(plan):
    d = plan["design"]
    cfg = iv.ChangeConfig(
        **{k: (tuple(d[k]) if k == "taps" else d[k]) for k in iv.ChangeConfig.__annotations__}
    )
    if d["output"] != 2 * cfg.width or d["embedding"] != cfg.width:
        raise ValueError("Each half needs the same hidden size")
    return Student(cfg)


def initial(plan):
    torch.manual_seed(plan["optimizer"]["seed"])
    return new_student(plan)


def build(plan, device):
    if tuple(plan["arms"]) != ARMS:
        raise ValueError("Incomplete set of paired interventions")
    template = initial(plan)
    signature = core.state_digest(template.state_dict())
    return {name: copy.deepcopy(template).to(device) for name in ARMS}, signature


def residual_targets(raw: Targets, plan: dict):
    prior = plan["design"]["prior_ticks"]
    return Targets(iv.innovation(raw.speech, prior)[0], iv.innovation(raw.mid, prior)[0], raw.final)


@torch.no_grad()
def taps(models, frames, plan):
    depth = tuple(plan["design"]["taps"])
    return {k: iv.frozen_taps(model, frames, depth)[0].taps for k, model in models.items()}


def validate(models, data, plan):
    spec = plan["source"]
    p = plan["optimizer"]
    width = plan["design"]["tapped_width"]
    if set(models) != {"wide", "continued"} or set(data) != set(spec["inputs"]):
        raise ValueError("Expected both frozen widths and all numeric fields")
    device = data["x"].device
    n = spec["windows"]
    if (
        not 0 < p["subset"] <= n
        or data["x"].shape[2:] != (4, plan["design"]["channels"])
        or any(
            data[k].shape != (n, *shape)
            or data[k].device != device
            or data[k].dtype != getattr(torch, dtype)
            for k, (dtype, *shape) in spec["inputs"].items()
        )
        or any(
            model.training
            or any(t.requires_grad or t.device != device for t in model.parameters())
            or model.cfg.width != (width if name == "wide" else width // 2)
            or model.cfg.features != plan["design"]["channels"]
            or model.cfg.layers < plan["design"]["taps"][-1]
            for name, model in models.items()
        )
        or not 0 <= plan["loss"]["lag"] < data["x"].size(1) - 1
        or not all(0 < plan["loss"][k] < float("inf") for k in ("speech", "mid", "final", "change"))
    ):
        raise ValueError("Changed frozen input, encoder or teacher targets")
    return device, n


def fit(encoders, data, plan, amp=False):
    start = time.monotonic()
    device, n = validate(encoders, data, plan)
    p = plan["optimizer"]
    ids = np.random.default_rng(p["norm_seed"]).permutation(n)[: p["subset"]]
    stats = core.channel_stats(data, torch.as_tensor(ids, device=device))
    models, signature = build(plan, device)
    optimizers = {
        k: torch.optim.AdamW(
            m.parameters(), lr=p["lr"], weight_decay=p["wd"], betas=tuple(p["betas"])
        )
        for k, m in models.items()
    }
    g = torch.Generator(device=device).manual_seed(p["seed"])
    scale = 256 if amp else 1
    total = math.ceil(n / p["batch"]) * p["epochs"]
    one = models[ARMS[0]]
    proof = {
        "initial": signature,
        "permutation": core.order_digest(ids),
        "updates": 0,
        "windows": 0,
        "epochs": [],
        "backoffs": [],
        "trainable": sum(v.numel() for v in one.parameters()),
        "branch": sum(v.numel() for v in one.change.parameters()),
    }
    for epoch, order in enumerate(core.epochs(n, p), 1):
        sums = torch.zeros((len(ARMS), 5), dtype=torch.float64, device=device)
        for ix in torch.as_tensor(order, device=device).split(p["batch"]):
            step = proof["updates"] + 1
            raw = core.normalize_targets(data, ix, stats)
            y = residual_targets(raw, plan)
            frames = data["x"][ix].flatten(1, 2).float() / plan["source"]["quant"]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                features = FrozenBatch(frames, taps(encoders, frames, plan))
            values, scale = core.update(
                models,
                optimizers,
                features,
                y,
                g,
                scale,
                step,
                core.rate(step, total, p),
                plan,
                amp,
                proof["backoffs"],
            )
            sums.add_(values.double(), alpha=len(ix))
            proof["updates"] = step
            proof["windows"] += len(ix)
            if step % 300 == 0:
                print("step", step, total, round(time.monotonic() - start, 2), scale, flush=True)
            if time.monotonic() - start > p["clock_cap_s"]:
                raise TimeoutError("Training budget exceeded")
        loss = dict(zip(ARMS, (sums / n).tolist(), strict=True))
        proof["epochs"].append(
            {"epoch": epoch, "order": core.order_digest(order), "loss": loss, "scale": scale}
        )
        print(
            "epoch",
            epoch,
            *(round(v[0], 6) for v in loss.values()),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    return models, proof


def read_parent(path, record):
    if path.is_symlink() or core.digest(path) != record["export"]:
        raise ValueError("Unverified parent weights")
    item = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if set(item) != {"config", "weights"} or item["config"] != record["config"]:
        raise ValueError("Unexpected fields in parent export")
    model = StreamingAffect(EncoderConfig(**item["config"]))
    model.load_state_dict(item["weights"], strict=True)
    if (
        core.state_digest(model.state_dict()) != record["state"]
        or sum(t.numel() for t in model.parameters()) != record["parameters"]
        or not all(t.isfinite().all() for t in model.state_dict().values())
        or not model.scale.gt(0).all()
    ):
        raise ValueError("Altered parent weights")
    return model.requires_grad_(False).eval()


def configuration(root, job, request):
    if (
        request["job"] != job
        or request["purpose"] != "causal_innovation"
        or request["gpu"] != "T4"
        or not re.fullmatch("[a-f0-9]{32}", job)
    ):
        raise ValueError("Unexpected job identity")
    for name, sha in request["files"].items():
        core.restore(root, name, sha)
    plan = json.loads((root / "innovation_plan.json").read_bytes())
    lock = json.loads((root / "innovation_inputs.json").read_bytes())
    core.validate_index(plan, lock["shards"])
    if (
        lock["plan"] != request["files"]["innovation_plan.json"]
        or set(lock["parents"]) != {"continued", "wide"}
        or any(
            request["files"][name + ".pt"] != spec["export"]
            for name, spec in lock["parents"].items()
        )
        or any(request["files"][item["path"]] != item["sha256"] for item in lock["shards"])
        or any(request["files"][name] != digest for name, digest in lock["modules"].items())
        or set(request["files"])
        != {
            "innovation_plan.json",
            "innovation_inputs.json",
            "continued.pt",
            "wide.pt",
            *lock["modules"],
            *(r["path"] for r in lock["shards"]),
        }
    ):
        raise ValueError("Unbound training source")
    return plan, lock


def save(out, models, plan_sha):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Refusing to overwrite training artifacts")
    outputs = {}
    for arm, model in models.items():
        weights = model.cpu().state_dict()
        if not all(t.isfinite().all() for t in weights.values()):
            raise FloatingPointError("Invalid learned change path")
        path = out / (arm + ".pt")
        torch.save({"arm": arm, "plan": plan_sha, "weights": weights}, path)
        outputs[arm] = {"file": core.digest(path), "state": core.state_digest(weights)}
    return outputs


def run(root, job):
    start = time.monotonic()
    src = root / "request.json"
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name().split():
        raise ValueError("Expected T4")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    request = json.loads(src.read_bytes())
    plan, lock = configuration(root, job, request)
    parents = {
        name: read_parent(root / (name + ".pt"), info).cuda()
        for name, info in lock["parents"].items()
    }
    data = core.load_data(root, plan, lock["shards"], "cuda")
    print("ready", job, len(data["x"]), round(time.monotonic() - start, 2), flush=True)
    models, proof = fit(parents, data, plan, amp=True)
    if any(
        core.state_digest(parent.state_dict()) != lock["parents"][name]["state"]
        for name, parent in parents.items()
    ):
        raise ValueError("Frozen parent changed")
    out = root / "results"
    outputs = save(out, models, lock["plan"])
    info = {
        "job": job,
        "request": core.digest(src),
        "proof": proof,
        "outputs": outputs,
        "gpu": torch.cuda.get_device_name(),
        "seconds": time.monotonic() - start,
        "peak": torch.cuda.max_memory_allocated(),
        "torch": str(torch.__version__),
    }
    if info["seconds"] > plan["optimizer"]["clock_cap_s"]:
        raise TimeoutError("Complete job exceeded budget")
    with (out / "receipt.json").open("x") as f:
        json.dump(info, f, indent=2, allow_nan=False)
    print("sealed", job, round(info["seconds"], 1), info["peak"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    run(Path.cwd(), parser.parse_args().job)
