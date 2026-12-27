import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
else:
    from streaming_affect import EncoderConfig, StreamingAffect


class Examples:
    def __init__(self, data, device):
        if set(data) != {"ticks", "train", "classes", "y", "votes", "frames"}:
            raise ValueError("Only de-identified development features are allowed")
        self.device = device
        self.ticks = data["ticks"]
        train, y, classes = data["train"], data["y"], data["classes"]
        frames, votes = data["frames"], data["votes"]
        n = len(self.ticks)
        if (
            self.ticks.shape != (n,)
            or self.ticks.dtype.kind not in "iu"
            or n < 4
            or self.ticks.min() < 1
            or train.dtype.kind != "b"
            or any(x.shape != (n,) for x in (train, y, classes))
            or y.dtype.kind not in "iu"
            or classes.dtype.kind not in "iu"
            or set(classes[train]) != {6, 8}
            or set(classes[~train]) != {6, 8}
            or np.any(y >= classes)
            or np.any(y < 0)
            or votes.shape != (n, 8)
            or not np.isfinite(votes).all()
            or votes.min() < 0
            or not np.allclose(votes.sum(1), 1, atol=0.0005)
            or frames.shape != (int(self.ticks.sum()) * 4, 42)
            or frames.dtype != np.int8
        ):
            raise ValueError("Invalid training or validation examples")
        self.train = np.flatnonzero(train)
        self.dev = np.flatnonzero(~train)
        self.corpus = np.where(classes == 6, "cremad", "ravdess")
        weights = np.zeros(n, dtype=np.float32)
        for k in (6, 8):
            here = train & (classes == k)
            weights[here] = len(self.train) / (2 * here.sum())
        self.weight = torch.as_tensor(weights, device=device)
        self.targets = np.stack((np.eye(8)[y], votes), axis=1)
        self.labels = torch.as_tensor(self.targets, device=device, dtype=torch.float32)
        offsets = np.cumsum(self.ticks, dtype=np.int64) - self.ticks
        self.starts = torch.as_tensor(offsets, device=device)
        self.lengths = torch.as_tensor(self.ticks.astype(np.int64), device=device)
        self.frames = torch.as_tensor(frames.reshape(-1, 4, 42), device=device)
        self.axis = torch.arange(int(self.ticks.max()), device=device)

    def batch(self, ids):
        pos = self.axis[: int(self.ticks[ids].max())]
        indices = torch.as_tensor(ids, device=self.device)
        valid = pos < self.lengths[indices, None]
        locations = torch.where(valid, self.starts[indices, None] + pos, 0)
        x = self.frames[locations].masked_fill(~valid[..., None, None], 0)
        return x.flatten(1, 2).float().div_(31.75), valid


def augment(x, center, ticks, config, rng):
    active = rng.random(len(ticks)) < config["probability"]
    limit = np.floor(ticks * config["max_fraction"]).astype(np.int64)
    width = active * np.minimum(limit, config["width_ticks"])
    first = rng.integers(ticks - width + 1)
    pairs = torch.as_tensor(np.stack([first, first + width]), device=x.device)
    t = torch.arange(x.shape[1] // 4, device=x.device)
    mask = (pairs[0, :, None] <= t) & (t < pairs[1, :, None])
    return torch.where(mask.repeat_interleave(4, dim=1)[..., None], center, x)


def groups(model, mode, spec):
    active = set(spec["groups"][mode])
    depth = len(model.layers)
    buckets = {}
    for name, param in model.named_parameters():
        section, index, *_ = name.split(".")
        param.requires_grad_(section in active)
        if not param.requires_grad:
            continue
        if section in {"listener", "head"}:
            rate = spec["head_rate"]
        else:
            if section == "layers":
                distance = depth - 1 - int(index)
            else:
                distance = {"pool": 0, "norm": 0, "down": depth, "frame": depth + 1}[
                    section
                ]
            rate = spec["body_rate"] * spec["layer_decay"] ** distance
        buckets.setdefault(rate, []).append(param)
    return [{"params": ps, "lr": r} for r, ps in buckets.items()]


def losses(pred, targets, label_weights):
    ce = -(pred.log_softmax(-1) * targets).sum(-1)
    return ce[:, 0] * label_weights[0] + ce[:, 1] * label_weights[1]


def multiplier(step, total, spec):
    warmup = max(1, math.ceil(total * spec["warmup_fraction"]))
    if not 0 <= step < total:
        raise ValueError("Unexpected optimizer step")
    if step < warmup:
        return (step + 1) / warmup
    floor = spec["final_rate_fraction"]
    phase = math.pi * (step + 1 - warmup) / (total - warmup)
    return floor + (1 - floor) * (1 + math.cos(phase)) / 2


@torch.no_grad()
def validate(model, data, spec, functions):
    model.eval()
    calibrate, calibrated, risk = functions
    pieces = []
    size = spec["batch_size"]
    for i in range(0, len(data.dev), size):
        actor, listener, _ = model(*data.batch(data.dev[i : i + size]))
        pieces.append(torch.stack((actor, listener), dim=1))
    outputs = torch.cat(pieces).cpu().numpy()
    if not np.isfinite(outputs).all():
        raise ValueError("Nonfinite development logits")
    y = np.einsum("i,nij->nj", spec["label_weights"], data.targets[data.dev])
    corpus = data.corpus[data.dev]
    pair = (outputs[:, 0].astype(float), outputs[:, 1].astype(float))
    params = calibrate(*pair, y, corpus)
    loss = risk(calibrated(*pair, params), y, corpus)
    if not np.isfinite(loss):
        raise ValueError("Nonfinite development loss")
    return outputs, {"loss": loss, "calibration": params}


def fit(initial, data, spec, mode, seed, functions):
    cfg = initial["config"] | {"dropout": spec["dropout"]}
    model = StreamingAffect(EncoderConfig(**cfg))
    model.load_state_dict(initial["weights"], strict=True)
    model.to(data.device)
    opt = torch.optim.AdamW(
        groups(model, mode, spec), weight_decay=spec["weight_decay"]
    )
    rates = [g["lr"] for g in opt.param_groups]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    size = spec["batch_size"]
    total = math.ceil(len(data.train) / size) * spec["epochs"]
    step, best, selected = 0, math.inf, None
    grid, logits, permutations = [], [], []
    start = time.monotonic()
    for epoch in range(spec["epochs"] + 1):
        running = torch.zeros((), device=data.device)
        if epoch:
            model.train()
            order = rng.permutation(data.train)
            permutations.append(
                hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
            )
            for i in range(0, len(order), size):
                ids = order[i : i + size]
                frames, valid = data.batch(ids)
                x = augment(
                    frames, model.center, data.ticks[ids], spec["time_mask"], rng
                )
                ix = torch.as_tensor(ids, device=data.device)
                factor = multiplier(step, total, spec)
                for g, base in zip(opt.param_groups, rates, strict=True):
                    g["lr"] = base * factor
                opt.zero_grad(set_to_none=True)
                actor, listener, _ = model(x, valid)
                pred = torch.stack((actor, listener), 1)
                loss = losses(pred, data.labels[ix], spec["label_weights"])
                cost = (loss * data.weight[ix]).mean()
                running.add_(cost.detach() * len(ids))
                cost.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), spec["clip_norm"], error_if_nonfinite=True
                )
                opt.step()
                step += 1
        outputs, stats = validate(model, data, spec, functions)
        logits.append(outputs)
        grid.append(
            stats
            | {
                "epoch": epoch,
                "training": running.item() / len(data.train) if epoch else None,
            }
        )
        if stats["loss"] < best:
            best = stats["loss"]
            selected = epoch
            snapshot = {
                "weights": {
                    k: v.detach().to(device="cpu", copy=True)
                    for k, v in model.state_dict().items()
                },
                "config": cfg,
                "calibration": stats["calibration"],
            }
        print(
            mode,
            seed,
            epoch,
            round(stats["loss"], 6),
            selected,
            round(time.monotonic() - start, 2),
            flush=True,
        )
    if step != total or selected is None:
        raise ValueError("Missing development epoch")
    return (
        snapshot,
        {
            "grid": grid,
            "selected": selected,
            "permutations": permutations,
            "steps": step,
            "updated_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "seconds": time.monotonic() - start,
        },
        np.stack(logits),
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore(root, name, expected):
    path = root / name
    if not path.is_file():
        parts = sorted(root.glob(name + ".part*"))
        if not parts or any(
            p.name != f"{name}.part{i:03}" for i, p in enumerate(parts)
        ):
            raise ValueError("Missing file or model fragments")
        with path.open("xb") as f:
            for part in parts:
                with part.open("rb") as r:
                    shutil.copyfileobj(r, f)
    if digest(path) != expected:
        raise ValueError(f"Inconsistent file identity: {name}")


def train(root, target, job):
    from adapted_metric import calibrate, calibrated, risk

    request = root / "request.json"
    trial = json.loads(request.read_bytes())
    if trial["job"] != job or not torch.cuda.is_available():
        raise ValueError("Mismatched run or missing CUDA accelerator")
    for key, expected in trial["files"].items():
        restore(root, key, expected)
    plan = json.loads((root / "adaptation_plan.json").read_bytes())
    device = "cuda"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    results = {
        "job": job,
        "request": digest(request),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "runs": {},
    }
    target.mkdir(exist_ok=True)
    with np.load(root / "examples.npz", allow_pickle=False) as f:
        examples = Examples(f, device)
    for name in plan["models"]:
        source = torch.load(
            root / (name + ".pt"), map_location="cpu", weights_only=True
        )
        for seed in plan["train"]["seeds"]:
            for mode in plan["train_modes"]:
                key = f"{name}.{mode}.{seed}"
                torch.cuda.reset_peak_memory_stats()
                snap, info, scores = fit(
                    source,
                    examples,
                    plan["train"],
                    mode,
                    seed,
                    (calibrate, calibrated, risk),
                )
                print(key, info["selected"], info["seconds"], flush=True)
                if abs(info["grid"][0]["loss"] - trial["parents"][name]["loss"]) > 2e-5:
                    raise ValueError("Initial checkpoint differs from linear probe")
                if mode == "readout":
                    snap["weights"] = {
                        k: v
                        for k, v in snap["weights"].items()
                        if k.split(".")[0] in plan["train"]["groups"][mode]
                    }
                weights = target / (key + ".pt")
                valid = target / (key + ".npy")
                torch.save(snap, weights)
                np.save(valid, scores, allow_pickle=False)
                results["runs"][key] = info | {
                    "weights": digest(weights),
                    "predictions": digest(valid),
                    "peak_allocated": torch.cuda.max_memory_allocated(),
                }
                del snap
                path = target / "receipt.json"
                temporary = target / "receipt.next"
                temporary.write_text(
                    json.dumps(results, indent=2, allow_nan=False) + "\n"
                )
                temporary.replace(path)
        del source


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    train(Path.cwd(), Path.cwd() / "results", cli.parse_args().job)
