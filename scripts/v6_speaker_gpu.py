import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__:
    from scripts import v6_exits_gpu as exits
else:
    import v6_exits_gpu as exits

base = exits.base
listener = exits.listener
DOMAINS = (6, 7, 8)


def assignment(speakers, domain, train, mode, seed, cfg):
    if (
        mode not in ("speaker", "permuted")
        or domain.shape != train.shape
        or domain.ndim != 1
        or train.dtype.kind != "b"
        or domain.dtype.kind not in "iu"
        or speakers.dtype.kind != "i"
        or speakers.shape != domain.shape
        or set(domain[train]) != set(DOMAINS)
        or set(domain) != set(DOMAINS)
        or (speakers[~train] != -1).any()
    ):
        raise ValueError("Unexpected training speaker inventory")
    result = speakers.copy()
    for block in DOMAINS:
        subset = (domain == block) & train
        ids = np.unique(speakers[subset])
        if len(ids) < 2 or not np.array_equal(ids, np.arange(len(ids))):
            raise ValueError("Missing local speaker codes")
        if mode == "permuted":
            rng = np.random.default_rng([cfg["permute_seed"], seed, block])
            result[subset] = rng.permutation(speakers[subset])
    return result


def vocabulary(speakers, domain, device):
    sizes = [int(speakers[domain == block].max()) + 1 for block in DOMAINS]
    offsets = np.cumsum([0, *sizes[:-1]])
    groups = torch.as_tensor(np.repeat(DOMAINS, sizes), device=device)
    targets = np.where(speakers < 0, -1, speakers + offsets[domain - 6])
    return groups, torch.as_tensor(targets, device=device, dtype=torch.int64)


def masked_log_softmax(logits, allowed):
    return logits.masked_fill(~allowed, -torch.inf).log_softmax(dim=1)


def divergence(logits, allowed):
    scores = masked_log_softmax(logits, allowed)
    return (scores.exp() * scores.masked_fill(~allowed, 0)).sum(1) + allowed.sum(1).to(
        scores.dtype
    ).log()


class SpeakerProbe:
    def __init__(self, speakers, domain, width, seed, device, cfg):
        self.groups, self.target = vocabulary(speakers, domain, device)
        self.cfg = cfg
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(cfg["seed"] + seed)
            self.network = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, cfg["hidden"]),
                nn.GELU(),
                nn.Linear(cfg["hidden"], len(self.groups)),
            ).to(device)
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=cfg["rate"], weight_decay=cfg["decay"]
        )

    def step(self, features, ids, domain, weight):
        target = self.target[ids]
        allowed = domain[:, None] == self.groups[None, :]
        self.optimizer.zero_grad(set_to_none=True)
        log_probs = masked_log_softmax(self.network(features.detach()), allowed)
        loss = nn.functional.nll_loss(log_probs, target, reduction="none")
        (weight * loss).mean().backward()
        nn.utils.clip_grad_norm_(
            self.network.parameters(), self.cfg["max_norm"], error_if_nonfinite=True
        )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.network.requires_grad_(False)
        try:
            kl = divergence(self.network(features), allowed)
        finally:
            self.network.requires_grad_(True)
        stats = torch.stack(
            (loss.detach(), kl.detach(), (log_probs.detach().argmax(1) == target).to(kl.dtype)), 1
        )
        return kl, (stats * weight[:, None]).sum(0)


def tapped(reader, frames, valid):
    seen = []

    def collect(_module, _args, output):
        if not seen:
            seen.append(output)

    with reader.pool.register_forward_hook(collect):
        raw = reader(frames, valid)
    if list(raw) != list(exits.DEPTHS) or len(seen) != 1:
        raise ValueError("Missing full-depth representation")
    return raw, seen[0]


def trials(protocol):
    return [(mode, seed) for seed in protocol["base"]["seeds"] for mode in protocol["regimes"]]


def fit(initial, data, plan, seed, protocol, mode, speakers):
    probe_cfg = protocol["probe"]
    coefficients = protocol["base"]["loss"]
    labels = assignment(speakers, data.codes, np.asarray(speakers) >= 0, mode, seed, probe_cfg)
    if not np.array_equal(np.flatnonzero(labels >= 0), data.train):
        raise ValueError("Training roster mismatch")
    cfg = plan["train"]
    model = listener.network(initial).to(data.device)
    reader = exits.ExitReader(model.eval())
    detector = SpeakerProbe(
        labels, data.codes, model.head[-1].in_features, seed, data.device, probe_cfg
    )
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = cfg["dropout"]
    optimizer = torch.optim.AdamW(base.groups(model, "all", cfg), weight_decay=cfg["weight_decay"])
    rates = [g["lr"] for g in optimizer.param_groups]
    torch.manual_seed(seed)
    size = cfg["batch_size"]
    steps = math.ceil(len(data.train) / size) * cfg["epochs"]
    step = 0
    started = time.monotonic()
    permutations, masks = [], []
    grid, logits = [], []
    best = math.inf
    for epoch in range(cfg["epochs"] + 1):
        running = torch.zeros((), device=data.device)
        totals = torch.zeros(3, device=data.device)
        if epoch:
            order = listener.epoch_order(data, seed, epoch)
            permutations.append(hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
            rng = np.random.default_rng([epoch, seed, 911])
            reader.train()
            record = exits.MaskAudit(rng)
            for offset in range(0, len(order), size):
                ids = order[offset : offset + size]
                frames, valid = data.batch(ids)
                frames = base.augment(
                    frames, model.center, data.ticks[ids], cfg["time_mask"], record
                )
                ix = torch.as_tensor(ids, device=data.device)
                factor = base.multiplier(step, steps, cfg)
                for group, rate in zip(optimizer.param_groups, rates, strict=True):
                    group["lr"] = rate * factor
                optimizer.zero_grad(set_to_none=True)
                raw, pooled = tapped(reader, frames, valid)
                kl, stats = detector.step(pooled, ix, data.domain[ix], data.weight[ix])
                totals.add_(stats)
                row = exits.loss(
                    raw, data.labels[ix], data.domain[ix], cfg["label_weights"], coefficients
                )
                total = ((row + probe_cfg["weight"] * kl) * data.weight[ix]).mean()
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg["clip_norm"], error_if_nonfinite=True
                )
                optimizer.step()
                running.add_(total.detach() * len(ids))
                step += 1
            masks.append(record.trace.hexdigest())
        scores = exits.development(reader, data, size)
        checks = exits.calibrations(scores, data, plan)
        summary = checks[-1]
        logits.append(scores)
        grid.append(
            {
                "depths": checks,
                "probe": (totals / len(data.train)).tolist() if epoch else None,
                "training_loss": float(running.item() / len(data.train)) if epoch else None,
            }
        )
        if summary["loss"] < best:
            best = summary["loss"]
            selected = epoch
            chosen = {
                "weights": {
                    k: v.detach().to(device="cpu", copy=True) for k, v in model.state_dict().items()
                },
                "config": initial["config"] | {"dropout": cfg["dropout"]},
            }
        print(
            seed,
            epoch,
            round(summary["loss"], 6),
            selected,
            round(time.monotonic() - started, 1),
            flush=True,
        )
    if not math.isfinite(best) or step != steps:
        raise ValueError("Invalid optimization")
    return (
        chosen,
        {
            "selected": selected,
            "assignment": hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest(),
            "steps": step,
            "permutations": permutations,
            "masks": masks,
            "grid": grid,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - started,
        },
        np.stack(logits),
    )


def run(root, job):
    request = root / "request.json"
    job_data = json.loads(request.read_bytes())
    if job_data["job"] != job or not torch.cuda.is_available():
        raise ValueError("Unexpected launch")
    for name, tag in job_data["files"].items():
        base.restore(root, name, tag)
    plan = json.loads((root / "listener_growth_plan.json").read_bytes())
    registration = json.loads((root / "exits_plan.json").read_bytes())
    parent = job_data["parent"]
    protocol = json.loads((root / "speaker_plan.json").read_bytes())
    if (
        parent != "wide"
        or protocol["base"]["schedule"] != plan["train"]
        or protocol["base"]["loss"] != registration["loss"]["shared"]
    ):
        raise ValueError("Changed matched baseline")
    if (
        parent not in registration["studies"]
        or registration["depths"] != [4, 8, 12]
        or registration["seed_order"] != plan["train"]["seeds"]
    ):
        raise ValueError("Exit protocol mismatch")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    target = root / "results"
    target.mkdir(exist_ok=True)
    result = {
        "job": job,
        "request": base.digest(request),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "runs": {},
    }
    with np.load(root / "examples.npz", allow_pickle=False) as bank:
        arrays = dict(bank)
    data = listener.Examples(arrays, "mixed", "cuda")
    state = torch.load(root / (parent + ".pt"), map_location="cpu", weights_only=True)
    if state["config"]["width"] != registration["widths"][parent]:
        raise ValueError("Wrong starting width")
    speakers = np.load(root / "identities.npy", allow_pickle=False)
    for mode, seed in trials(protocol):
        key = f"{mode}.{seed}"
        print(key, flush=True)
        torch.cuda.reset_peak_memory_stats()
        chosen, info, logits = fit(state, data, plan, seed, protocol, mode, speakers)
        path = target / (key + ".pt")
        dev = target / (key + ".npy")
        torch.save(chosen, path)
        np.save(dev, logits, allow_pickle=False)
        result["runs"][key] = info | {
            "weights": base.digest(path),
            "predictions": base.digest(dev),
            "peak_allocated": torch.cuda.max_memory_allocated(),
        }
        print("verified", key, info["selected"], round(info["seconds"], 2), flush=True)
        del chosen, logits
        step = target / "receipt.next"
        step.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        step.replace(target / "receipt.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    run(Path.cwd(), cli.parse_args().job)
