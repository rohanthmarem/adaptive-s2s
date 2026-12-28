import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.resolution import DetailConfig, frozen_taps
from adaptive_s2s.resolution_loss import (
    ResolutionStudent,
    channel_stats,
    normalize_targets,
    predictions_loss,
)
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state_digest(weights):
    checksum = hashlib.sha256()
    for name in sorted(weights):
        value = weights[name].detach().cpu().contiguous().numpy()
        checksum.update(json.dumps([name, str(value.dtype), value.shape]).encode())
        checksum.update(value.tobytes())
    return checksum.hexdigest()


def branch_config(plan):
    parent = plan["baseline"]
    d = plan["design"]
    return DetailConfig(
        features=parent["features"],
        base_width=parent["width"],
        taps=tuple(parent["taps"]),
        dilations=tuple(d["dilations"]),
        **{
            k: d[k]
            for k in (
                "substep",
                "width",
                "heads",
                "expansion",
                "layers",
                "kernel",
                "frame_kernel",
                "hidden",
                "dropout",
            )
        },
    )


def epochs(n, p):
    g = np.random.default_rng(p["order_seed"])
    for _ in range(p["epochs"]):
        yield g.permutation(n)


def order_digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def rate(step, total, p):
    warm = max(1, int(p["warm_fraction"] * total))
    if step <= warm:
        return p["lr"] * step / warm
    phase = (step - warm) / (total - warm)
    return p["lr"] * (0.05 + 0.95 * math.cos(0.5 * math.pi * phase) ** 2)


def initialization(plan, device):
    torch.manual_seed(plan["optimizer"]["seed"])
    return ResolutionStudent(branch_config(plan)).to(device)


def prepared_base(path, plan, export=None):
    if digest(path) != (export or plan["baseline"]["hash"]):
        raise ValueError("Wrong frozen checkpoint")
    snap = torch.load(path, map_location="cpu", weights_only=True)
    cfg = EncoderConfig(**snap["config"])
    spec = plan["baseline"]
    if (
        cfg.width != spec["width"]
        or cfg.features != spec["features"]
        or cfg.layers != spec["taps"][-1]
    ):
        raise ValueError("Unexpected parent configuration")
    model = StreamingAffect(cfg)
    model.load_state_dict(snap["weights"], strict=True)
    if (
        sum(t.numel() for t in model.parameters()) != spec["parameters"]
        or not model.scale.gt(0).all()
        or not all(t.isfinite().all() for t in model.state_dict().values())
    ):
        raise ValueError("Corrupt or inconsistent frozen weights")
    return model.requires_grad_(False).eval()


def random_state(device):
    return torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()


def restore_random(device, stamp):
    if device.type == "cuda":
        torch.cuda.set_rng_state(stamp, device)
    else:
        torch.set_rng_state(stamp)


def update(models, optimizers, features, y, g, scale, step, lr, plan, amp, backoffs):
    device = features.frames.device
    rng = random_state(device)
    cursor = g.get_state()
    for attempt in range(5):
        g.set_state(cursor)
        records = []
        norms = []
        for name, model in models.items():
            restore_random(device, rng)
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                pred = model(features, name, g if name == "shuffled" else None)
            loss, terms = predictions_loss(pred, y, plan["loss"])
            (loss * scale).backward()
            params = list(model.parameters())
            if any(t.grad is None for t in params):
                raise ValueError("Incomplete gradient coverage")
            torch._foreach_mul_([t.grad for t in params], 1.0 / scale)
            norms.append(torch.nn.utils.clip_grad_norm_(params, plan["optimizer"]["clip"]))
            records.append(torch.cat([loss.detach().reshape(1), terms]))
        terms = torch.stack(records)
        amplitudes = torch.stack(norms)
        if (terms.isfinite().all() & amplitudes.isfinite().all()).item():
            for optimizer in optimizers.values():
                optimizer.param_groups[0]["lr"] = lr
                optimizer.step()
            return terms, scale
        if scale <= 1 or attempt >= 4 or not terms.isfinite().all():
            raise FloatingPointError("Unstable paired update")
        scale /= 2
        backoffs.append(step)
    raise AssertionError("No paired optimizer decision")


def fit(encoder, data, plan, amp=False, initial_scale=None):
    start = time.monotonic()
    p = plan["optimizer"]
    n = plan["source"]["windows"]
    device = data["x"].device
    if (
        set(data) != {"x", "speech", "mid", "final"}
        or any(x.shape[0] != n or x.device != device for x in data.values())
        or n < p["subset"]
        or encoder.training
        or any(t.requires_grad for t in encoder.parameters())
        or plan["conditions"] != ["ordered", "mean", "shuffled"]
    ):
        raise ValueError("Missing, inconsistent or trainable input")
    ids = np.random.default_rng(p["norm_seed"]).permutation(n)[: p["subset"]]
    stats = channel_stats(data, torch.as_tensor(ids, device=device))
    seed_model = initialization(plan, device)
    initial = state_digest(seed_model.state_dict())
    models = {k: copy.deepcopy(seed_model) for k in plan["conditions"]}
    del seed_model
    optimizers = {
        k: torch.optim.AdamW(
            m.parameters(), lr=p["lr"], betas=tuple(p["betas"]), weight_decay=p["wd"]
        )
        for k, m in models.items()
    }
    g = torch.Generator(device=device).manual_seed(p["perm_seed"])
    scale = initial_scale if initial_scale is not None else (256 if amp else 1)
    total = math.ceil(n / p["batch"]) * p["epochs"]
    proof = {
        "initial": initial,
        "permutation": order_digest(ids),
        "updates": 0,
        "windows": 0,
        "epochs": [],
        "backoffs": [],
        "trainable": sum(t.numel() for t in models["ordered"].parameters()),
        "branch": sum(t.numel() for t in models["ordered"].branch.parameters()),
    }
    for epoch, indices in enumerate(epochs(n, p), 1):
        sums = torch.zeros((len(models), 5), dtype=torch.float64, device=device)
        for ix in torch.as_tensor(indices, device=device).split(p["batch"]):
            step = proof["updates"] + 1
            y = normalize_targets(data, ix, stats)
            frames = data["x"][ix].flatten(1, 2).float() / plan["source"]["quant"]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                source = frozen_taps(encoder, frames, tuple(plan["baseline"]["taps"]))[0]
            values, scale = update(
                models,
                optimizers,
                source,
                y,
                g,
                scale,
                step,
                rate(step, total, p),
                plan,
                amp,
                proof["backoffs"],
            )
            sums.add_(values.double(), alpha=len(ix))
            proof["updates"] = step
            proof["windows"] += len(ix)
            if step % 300 == 0:
                print(
                    "step",
                    step,
                    total,
                    "s",
                    round(time.monotonic() - start, 2),
                    "scale",
                    scale,
                    flush=True,
                )
            if time.monotonic() - start > p["clock_cap_s"]:
                raise TimeoutError("Exceeded training budget")
        losses = dict(zip(models, (sums / n).tolist(), strict=True))
        proof["epochs"].append(
            {"epoch": epoch, "order": order_digest(indices), "loss": losses, "scale": scale}
        )
        print(
            "epoch",
            epoch,
            *(round(v[0], 6) for v in losses.values()),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    return models, proof


def restore(root, name, expected):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not name or path.as_posix() != name:
        raise ValueError("Unsafe upload path")
    target = root / name
    if not target.exists():
        parts = sorted(target.parent.glob(target.name + ".part*"))
        if not parts or [p.name for p in parts] != [
            f"{target.name}.part{i:03d}" for i in range(len(parts))
        ]:
            raise ValueError("Missing upload parts")
        with target.open("xb") as f:
            for part in parts:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, f, length=2**20)
    if not target.is_file() or digest(target) != expected:
        raise ValueError("Input digest mismatch")


def validate_index(plan, rows):
    source = plan["source"]
    if (
        len(rows) != source["shards"]
        or any(
            set(item) != {"path", "sha256", "examples"}
            or type(item["examples"]) is not int
            or item["examples"] <= 0
            or item["path"] != f"ssl_{i:03d}.npz"
            or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
            for i, item in enumerate(rows)
        )
        or sum(item["examples"] for item in rows) != source["windows"]
        or len({item["sha256"] for item in rows}) != len(rows)
    ):
        raise ValueError("Incorrect frame schedule")


def shard(path, shape_spec, row):
    if path.is_symlink() or digest(path) != row["sha256"]:
        raise ValueError("Changed representation shard")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(shape_spec) or len(z.files) != len(shape_spec):
            raise ValueError("Only registered arrays may be used")
        data = {k: z[k] for k in shape_spec}
    for name, (dtype, *shape) in shape_spec.items():
        arr = data[name]
        if (
            arr.dtype != np.dtype(dtype)
            or arr.shape != (row["examples"], *shape)
            or not np.isfinite(arr).all()
        ):
            raise ValueError("Nonconforming teacher arrays")
    return data


def load_data(root, plan, rows, device):
    validate_index(plan, rows)
    a = plan["source"]
    arrays = {
        name: torch.empty((a["windows"], *shape), dtype=getattr(torch, dtype), device=device)
        for name, (dtype, *shape) in a["inputs"].items()
    }
    start = 0
    for item in rows:
        end = start + item["examples"]
        for name, arr in shard(root / item["path"], a["inputs"], item).items():
            arrays[name][start:end].copy_(torch.from_numpy(arr))
        start = end
    return arrays


def run(root, job):
    started = time.monotonic()
    src = root / "request.json"
    request = json.loads(src.read_bytes())
    if (
        request["job"] != job
        or not re.fullmatch("[a-f0-9]{32}", job)
        or request["gpu"] != "T4"
        or not torch.cuda.is_available()
        or "T4" not in torch.cuda.get_device_name(0)
    ):
        raise ValueError("Wrong job or accelerator")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    for k, tag in request["files"].items():
        restore(root, k, tag)
    plan = json.loads((root / "resolution_plan.json").read_bytes())
    lock = json.loads((root / "resolution_inputs.json").read_bytes())
    if (
        lock["plan"] != request["files"]["resolution_plan.json"]
        or lock["export"] != request["files"]["parent.pt"]
        or any(row["sha256"] != request["files"][row["path"]] for row in lock["shards"])
    ):
        raise ValueError("Unbound input")
    model = prepared_base(root / "parent.pt", plan, export=lock["export"])
    if state_digest(model.state_dict()) != lock["state"]:
        raise ValueError("Unexpected starting weights")
    model = model.cuda()
    data = load_data(root, plan, lock["shards"], "cuda")
    print("ready", len(data["x"]), round(time.monotonic() - started, 2), flush=True)
    models, proof = fit(model, data, plan, amp=True)
    if state_digest(model.state_dict()) != lock["state"]:
        raise ValueError("Frozen parent changed")
    out = root / "results"
    out.mkdir(exist_ok=True)
    outputs = {}
    for key, m in models.items():
        weights = m.cpu().state_dict()
        if not all(t.isfinite().all() for t in weights.values()):
            raise FloatingPointError("Nonfinite final weights")
        path = out / (key + ".pt")
        torch.save({"arm": key, "plan": lock["plan"], "weights": weights}, path)
        outputs[key] = {"file": digest(path), "state": state_digest(weights)}
    result = {
        "job": job,
        "request": digest(src),
        "proof": proof,
        "outputs": outputs,
        "gpu": torch.cuda.get_device_name(0),
        "seconds": time.monotonic() - started,
        "peak": torch.cuda.max_memory_allocated(),
        "torch": str(torch.__version__),
    }
    if result["seconds"] > plan["optimizer"]["clock_cap_s"]:
        raise TimeoutError("Complete training job exceeded budget")
    with (out / "receipt.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("sealed", job, round(result["seconds"], 1), result["peak"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    run(Path.cwd(), parser.parse_args().job)
