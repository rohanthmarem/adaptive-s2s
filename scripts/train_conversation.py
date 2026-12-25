import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from adaptive_s2s.conversation_model import (
    LABELS,
    TICK,
    WINDOW,
    ConversationModel,
    detections,
)
from adaptive_s2s.delivery_model import (
    DEFAULT_MODEL,
    load_model,
    pack_codes,
    unpack_codes,
)


def dataset(directory, entries, split, frontend="acoustic"):
    inputs, labels, spans = [], [], {}
    offset = 0
    for row in entries:
        if row["split"] != split:
            continue
        with np.load(directory / f"{row['meeting']}.npz") as data:
            y = data["labels"]
            if frontend == "wavlm":
                x = np.load(directory / "wavlm" / f"{row['meeting']}.npy")
            else:
                x = data["x"]
        if len(x) != row["ticks"] or len(x) != len(y):
            raise ValueError("Misaligned samples")
        pad = -len(x) % WINDOW
        inputs.append(np.pad(x, [(0, pad)] + [(0, 0)] * (x.ndim - 1)))
        labels.append(np.pad(y, ((0, pad), (0, 0)), constant_values=-1))
        spans[row["meeting"]] = slice(offset, offset + len(x))
        offset += len(x) + pad
    x = torch.from_numpy(np.concatenate(inputs)).unflatten(0, (-1, WINDOW))
    y = torch.from_numpy(np.concatenate(labels)).unflatten(0, (-1, WINDOW))
    return x, y, spans


def ap(y, p):
    valid = y >= 0
    return float(average_precision_score(y[valid], p[valid]))


@torch.inference_mode()
def predict(model, inputs, discrete, device):
    scores, token_ids = [], []
    for chunk in inputs.split(128):
        latent = model.codec.encode(chunk.to(device, dtype=torch.float32), discrete=discrete)
        if discrete:
            ids = pack_codes(latent.cpu())
            latent = unpack_codes(ids).to(device)
            token_ids.append(ids)
        scores.append(model.logits(latent).sigmoid().cpu())
    ids = torch.cat(token_ids).flatten().numpy() if discrete else None
    return torch.cat(scores).flatten(0, 1).numpy(), ids


def fit(train, validation, args, variant):
    torch.manual_seed(args.seed)
    device = args.device
    model = ConversationModel(args.frontend)
    if args.frontend == "acoustic" and variant != "scratch":
        source = load_model(args.base)
        model.codec.encoder.load_state_dict(source.encoder.state_dict())
        model.codec.project.load_state_dict(source.project.state_dict())
    if variant == "frozen":
        model.codec.requires_grad_(False)
    model.to(device)
    x, y, _ = train
    val_x, val_y, _ = validation
    x, y = x.to(device), y.float().to(device)
    val_y = val_y.flatten(0, 1).numpy()
    discrete = variant != "continuous"
    weights = torch.tensor([6.0, 3.0], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00015)
    best = -1
    history = []
    for epoch in range(args.epochs):
        model.train()
        for idx in torch.randperm(len(x)).split(96):
            indices = idx.to(device)
            targets = y[indices]
            codes = model.codec.encode(x[indices].float(), discrete=discrete)
            outputs = model.logits(codes)
            losses = F.binary_cross_entropy_with_logits(
                outputs, targets.clamp_min(0), pos_weight=weights, reduction="none"
            )
            loss = (losses * (targets >= 0)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        schedule.step()
        model.eval()
        probs, _ = predict(model, val_x, discrete, device)
        results = [ap(target, score) for target, score in zip(val_y.T, probs.T, strict=True)]
        history.append(results)
        if np.mean(results) > best:
            best = np.mean(results)
            state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        print(variant, args.seed, epoch + 1, np.round(results, 4), flush=True)
    model.load_state_dict(state)
    return model, history


def match_events(truth, scores, threshold):
    scores = np.where(truth >= 0, scores, -1.0)
    hypotheses = detections(scores, threshold)
    edges = np.diff(np.r_[False, truth == 1, False].astype(np.int8))
    actual = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))
    matches = intersecting_events(actual, hypotheses)
    return np.array([len(matches), len(hypotheses), len(actual)])


def intersecting_events(actual, hypotheses):
    matches = set()
    a, b = 0, 0
    while a < len(actual) and b < len(hypotheses):
        left, right = actual[a]
        start, end = hypotheses[b]
        overlap = min(right, end) - max(left, start)
        union = max(right, end) - min(left, start)
        if overlap > 0 and overlap + 1e-9 >= 0.25 * union:
            matches.add(a)
            a += 1
            b += 1
        elif right < end:
            a += 1
        else:
            b += 1
    return matches


def event_stats(truth, probs, spans, threshold):
    tp, found, total = sum(match_events(truth[s], probs[s], threshold) for s in spans.values())
    minutes = sum(s.stop - s.start for s in spans.values()) * TICK / 60
    return {
        "threshold": float(threshold),
        "hits": int(tp),
        "predictions": int(found),
        "actual": int(total),
        "precision": float(tp / max(1, found)),
        "recall": float(tp / max(1, total)),
        "f1": float(2 * tp / max(1, found + total)),
        "false_alarms_per_10m": float((found - tp) * 10 / minutes),
    }


def report(data, probs, thresholds=None):
    _, labels, spans = data
    labels = labels.flatten(0, 1).numpy()
    result = {}
    for i, name in enumerate(LABELS):
        y, p = labels[:, i], probs[:, i]
        if thresholds is None:
            candidates = [event_stats(y, p, spans, t) for t in np.arange(0.05, 1, 0.05)]
            metrics = max(candidates, key=lambda m: m["f1"])
        else:
            metrics = event_stats(y, p, spans, thresholds[i])
        metrics.update(
            ap=ap(y, p),
            rate=float((y == 1).sum() / (y >= 0).sum()),
            by_meeting={k: ap(y[s], p[s]) for k, s in spans.items()},
        )
        result[name] = metrics
    return result


def run(args):
    torch.set_num_threads(3)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((args.data / "manifest.json").read_text())
    split_by_user = {}
    for entry in rows:
        for speaker in entry["speakers"].values():
            if split_by_user.setdefault(speaker, entry["split"]) != entry["split"]:
                raise ValueError(f"Participant {speaker} appears in more than one split")
    train, val = (dataset(args.data, rows, split, args.frontend) for split in ("train", "validation"))
    results = {}
    for variant in args.variants:
        model, curve = fit(train, val, args, variant)
        discrete = variant != "continuous"
        validation = report(val, predict(model, val[0], discrete, args.device)[0])
        thresholds = [validation[label]["threshold"] for label in LABELS]
        weights = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(
            {
                "weights": weights,
                "thresholds": thresholds,
                "frontend": args.frontend,
                "variant": variant,
                "seed": args.seed,
            },
            args.out / f"{variant}.pt",
        )
        results[variant] = {"validation": validation, "validation_curve": curve}
        (args.out / "validation.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Validation", {k: [v["validation"][s]["ap"] for s in LABELS] for k, v in results.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("data/conversation"))
    cli.add_argument("--out", type=Path, default=Path("out/conversation"))
    cli.add_argument("--base", type=Path, default=DEFAULT_MODEL)
    cli.add_argument("--frontend", choices=("wavlm", "acoustic"), default="acoustic")
    cli.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--epochs", type=int, default=24)
    cli.add_argument(
        "--variants",
        nargs="+",
        choices=["adapted", "frozen", "continuous", "scratch"],
        default=["adapted", "frozen", "continuous", "scratch"],
    )
    options = cli.parse_args()
    if options.frontend == "wavlm" and set(options.variants) - {"scratch", "continuous"}:
        cli.error("WavLM features require --variants scratch continuous")
    run(options)
