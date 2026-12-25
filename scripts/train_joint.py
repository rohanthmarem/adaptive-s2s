import argparse
import json
from pathlib import Path

import numpy as np
import torch
import train_conversation as temporal
import train_sbc as phrasing
from score_conversation import SEEDS, partitions, score
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from adaptive_s2s.conversation_model import (
    LABELS,
    WINDOW,
    ConversationModel,
    load_conversation,
)
from adaptive_s2s.conversation_units import CUES
from adaptive_s2s.delivery_model import quantize


def frame_targets(data, split):
    entries = json.loads((data / "manifest.json").read_text())
    partitions(entries)
    return temporal.dataset(data, entries, split, "wavlm")


def phrase_targets(data, split):
    entries = json.loads((data / "manifest.json").read_text())
    partitions(entries)
    return phrasing.units(data, entries, split)


def to_device(data, device):
    return tuple(v.to(device) if isinstance(v, torch.Tensor) else v for v in data)


def evaluate_validation(model, frames, units, device):
    model.eval()
    probabilities = temporal.predict(model, frames[0], True, device)[0]
    labels = frames[1].flatten(0, 1).numpy()
    aps = [temporal.ap(y, p) for y, p in zip(labels.T, probabilities.T, strict=True)]
    scores = phrasing.predict(model.unit_head, units, True, codec=model.codec)
    return [float(np.mean(aps)), float(average_precision_score(units[2].numpy(), scores))]


def fit(args, seed, train, validation):
    torch.manual_seed(seed)
    model = ConversationModel("wavlm", joint=True).to(args.device)
    (x, y, _), (u, indices, target, _) = train
    unit_weights = ((len(target) - target.sum(0)) / target.sum(0)).sqrt()
    event_weights = torch.tensor([6.0, 3.0], device=args.device)
    with torch.no_grad():
        model.unit_head.out[-1].bias.copy_(-unit_weights.log())
    optimizer = torch.optim.AdamW(
        [
            {"params": model.codec.parameters(), "lr": 0.0006},
            {"params": model.context.parameters(), "lr": 0.002},
            {"params": model.unit_head.parameters(), "lr": 0.002},
        ]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00003)
    best = -1.0
    history = []
    steps = max(1, min(len(x) // 96, len(target) // 128))
    for epoch in range(args.epochs):
        model.train()
        frame_batches = torch.randperm(len(x)).to(args.device).tensor_split(steps)
        unit_batches = torch.randperm(len(target)).to(args.device).tensor_split(steps)
        for a, b in zip(frame_batches, unit_batches, strict=True):
            frames = x[a].float()
            positions = indices[b]
            mask = positions != 0
            projected = model.codec.encode(torch.cat([frames, u[positions].float()]), discrete=False)
            event_z, unit_z = quantize(projected).split([len(a), len(b)])
            events = model.logits(event_z)
            valid = y[a] >= 0
            labels = y[a].float().clamp_min(0)
            event_loss = F.binary_cross_entropy_with_logits(
                events, labels, pos_weight=event_weights, reduction="none"
            )
            unit_loss = F.binary_cross_entropy_with_logits(
                model.unit_head.logits(unit_z, mask), target[b], pos_weight=unit_weights
            )
            dispersion = phrasing.diversity(projected, torch.cat([valid.any(2), mask]))
            loss = (event_loss * valid).mean() + unit_loss + 0.3 * dispersion
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        scores = evaluate_validation(model, *validation, args.device)
        history.append(scores)
        print(seed, epoch + 1, np.round(scores, 4), flush=True)
        if np.mean(scores) > best:
            best = np.mean(scores)
            chosen = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(chosen)
    frames, _ = validation
    result = temporal.report(frames, temporal.predict(model, frames[0], True, args.device)[0])
    usage = phrasing.utilization(model.cpu(), validation[1][0])
    if usage["largest_share"] >= 0.95:
        raise ValueError(f"Code collapse at seed {seed}")
    torch.save(
        {
            "variant": "joint",
            "frontend": "wavlm",
            "unit_labels": CUES,
            "weights": chosen,
            "seed": seed,
            "thresholds": [result[k]["threshold"] for k in LABELS],
            "validation": history,
            "validation_usage": usage,
        },
        args.out / f"{seed}.pt",
    )


def jitter(dataset, radius, seed=902):
    x, indices, y, rows = dataset
    bounds = {}
    for i, row in enumerate(rows):
        name = row["recording"]
        first = int(indices[i, 0])
        end = int(indices[i, row["n"] - 1]) + 1
        a, b = bounds.setdefault(name, (first, end))
        bounds[name] = min(a, first), max(b, end)
    offsets = np.random.default_rng(seed).integers(-radius, radius + 1, size=(len(rows), 2))
    moved = []
    for row, idx, (left, right) in zip(rows, indices, offsets, strict=True):
        lo, hi = bounds[row["recording"]]
        a = max(lo, min(int(idx[0]) + left, hi - 1))
        b = min(hi, a + WINDOW, max(a + 1, int(idx[row["n"] - 1]) + 1 + right))
        moved.append(np.pad(np.arange(a, b), (0, WINDOW - (b - a))))
    return x, torch.tensor(np.stack(moved)), y, rows


def test(args):
    result = {str(seed): {} for seed in args.seeds}
    for name, source in (("AMI", args.data), ("ICSI", args.data / "icsi")):
        frames = frame_targets(source, "test")
        for seed in args.seeds:
            metrics = score(args.out / f"{seed}.pt", frames)
            result[str(seed)][name] = metrics
            print(seed, name, round(metrics["macro_ap"], 4))
        del frames
    units = phrase_targets(args.data / "sbc", "test")
    shifted = jitter(units, 2)
    for seed in args.seeds:
        model = load_conversation(args.out / f"{seed}.pt")
        for name, items in (("SBC", units), ("jitter", shifted)):
            probs = phrasing.predict(model.unit_head, items, True, codec=model.codec)
            data = phrasing.evaluate(items, probs)
            result[str(seed)][name] = data
            print(seed, name, round(data["macro"], 4), np.round(list(data["ap"].values()), 3))
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


def main(args):
    torch.set_num_threads(3)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.test:
        test(args)
    else:
        train = (
            to_device(frame_targets(args.data, "train"), args.device),
            to_device(phrase_targets(args.data / "sbc", "train"), args.device),
        )
        validation = frame_targets(args.data, "validation"), phrase_targets(args.data / "sbc", "validation")
        for seed in args.seeds:
            fit(args, seed, train, validation)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/conversation"))
    p.add_argument("--out", type=Path, default=Path("out/conversation/joint"))
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--test", action="store_true")
    main(p.parse_args())
