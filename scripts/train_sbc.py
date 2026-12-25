import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from prepare_sbc import DIRECTORY
from score_conversation import partitions
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from adaptive_s2s.conversation_model import (
    TICK,
    WINDOW,
    SpeechProjection,
    load_conversation,
)
from adaptive_s2s.conversation_units import CUES, UnitDecoder
from adaptive_s2s.delivery_model import VOCAB, pack_codes, quantize, unpack_codes


def units(directory, entries, split):
    features, rows, indices = [], [], []
    offset = 1
    for record in entries:
        if record["split"] != split:
            continue
        name = record["meeting"]
        values = np.load(directory / "wavlm" / f"{name}.npy")
        for line in (directory / f"{name}.jsonl").read_text().splitlines():
            row = json.loads(line)
            start = round(row["start"] / TICK)
            end = min(len(values), round(row["end"] / TICK))
            if not 0 <= start < end <= start + WINDOW:
                raise ValueError("Bad intonation span")
            row["recording"] = name
            row["n"] = end - start
            indices.append(np.pad(np.arange(start + offset, end + offset), (0, WINDOW - (end - start))))
            rows.append(row)
        offset += len(values)
        features.append(values)
    X = torch.tensor(np.pad(np.concatenate(features), ((1, 0), (0, 0))))
    Y = torch.tensor([row["labels"] for row in rows], dtype=torch.float32)
    return X, torch.tensor(np.stack(indices)), Y, rows


class UnitModel(UnitDecoder):
    def __init__(self):
        super().__init__(SpeechProjection())


def sections(data, order, batch=128):
    x, indices, y, _ = data
    for idx in order.split(batch):
        parts = indices[idx]
        yield x[parts].float(), parts != 0, y[idx]


@torch.no_grad()
def predict(model, data, discrete, *, codec=None):
    codec = model.codec if codec is None else codec
    device = next(model.parameters()).device
    scores = []
    for values, mask, _ in sections(data, torch.arange(len(data[1]))):
        z = codec.encode(values.to(device), discrete=discrete)
        if discrete:
            z = unpack_codes(pack_codes(z.cpu())).to(device)
        scores.append(model.logits(z, mask.to(device)).cpu())
    return torch.cat(scores).numpy()


def matched(rows, targets, scores):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["speaker"] is not None and row["text"]:
            groups[row["recording"], row["speaker"], row["text"]].append(i)
    result = {}
    for dim, name in enumerate(CUES):
        correct = []
        for group in groups.values():
            pos = [i for i in group if targets[i, dim] == 1]
            neg = [i for i in group if targets[i, dim] == 0]
            for i, j in zip(pos, neg):
                correct.append(
                    (int(scores[i, dim] > scores[j, dim]) + int(scores[i, dim] >= scores[j, dim])) / 2
                )
        result[name] = {
            "pairs": len(correct),
            "correct": float(sum(correct)),
            "accuracy": float(np.mean(correct)) if correct else None,
        }
    return result


def evaluate(data, predictions):
    _, _, y, rows = data
    targets = y.numpy()
    ap = average_precision_score(targets, predictions, average=None)
    return {
        "ap": dict(zip(CUES, ap.tolist(), strict=True)),
        "macro": float(ap.mean()),
        "matched": matched(rows, targets, predictions),
    }


def diversity(latent, mask):
    weights = mask.unsqueeze(-1)
    total = mask.sum().clamp_min(1)
    mean = (latent * weights).sum((0, 1)) / total
    variance = ((latent - mean).square() * weights).sum((0, 1)) / total
    return (mean.square() + torch.relu(0.3 - (variance + 1e-5).sqrt()).square()).mean()


@torch.inference_mode()
def utilization(model, x):
    n = 0
    counts = None
    for batch in x[1:].split(4096):
        ids = pack_codes(model.codec.encode(batch.float()))
        occurrences = torch.bincount(ids, minlength=VOCAB)
        counts = occurrences if counts is None else counts + occurrences
        n += len(batch)
    return {"unique": int((counts > 0).sum()), "largest_share": float(counts.max() / n)}


def fit(args, variant, train, validation, seed):
    torch.manual_seed(seed)
    model = UnitModel()
    if variant in {"frozen", "adapted"}:
        model.codec = load_conversation(args.base).codec
        if variant == "frozen":
            model.codec.requires_grad_(False)
    discrete = variant not in ("continuous", "regularized-float")
    stable = variant in ("regularized", "regularized-float", "adapted")
    model.to(args.device)
    x, indices, y, rows = train
    weights = ((len(y) - y.sum(0)) / y.sum(0)).sqrt().to(args.device)
    data = x.to(args.device), indices.to(args.device), y.to(args.device), rows
    if stable:
        with torch.no_grad():
            model.out[-1].bias.copy_(-weights.log())
        opt = torch.optim.AdamW(
            [
                {"params": model.codec.parameters(), "lr": 0.00025 if variant == "adapted" else 0.0006},
                {"params": list(model.read.parameters()) + list(model.out.parameters()), "lr": 0.002},
            ]
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs, eta_min=0.00003 if stable else 0.00015
    )
    best = -1.0
    history = []
    for epoch in range(args.epochs):
        model.train()
        locked = variant == "frozen" or (variant == "adapted" and epoch < 2)
        if locked:
            model.codec.eval()
        for features, mask, targets in sections(data, torch.randperm(len(rows)).to(args.device)):
            latent = model.codec.encode(features, discrete=False)
            if locked:
                latent = latent.detach()
            z = quantize(latent) if discrete else latent
            logits = model.logits(z, mask)
            loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weights)
            if stable and not locked:
                loss = loss + 0.3 * diversity(latent, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        lr.step()
        model.eval()
        valid = predict(model, validation, discrete)
        score = average_precision_score(validation[2].numpy(), valid)
        history.append(float(score))
        if score > best:
            best = score
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(variant, seed, "validation", round(best, 4), "epoch", np.argmax(history) + 1, flush=True)
    torch.save(
        {"weights": state, "history": history, "variant": variant, "seed": seed, "labels": CUES},
        args.out / f"{variant}-{seed}.pt",
    )


def controls(train, test):
    y = train[2].numpy()
    targets = test[2].numpy()
    duration = [np.log(np.array([row["n"] for row in data[3]])[:, None]) for data in (train, test)]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    a = vectorizer.fit_transform(r["text"] for r in train[3])
    b = vectorizer.transform(r["text"] for r in test[3])
    results = {"rate": dict(zip(CUES, targets.mean(0).tolist(), strict=True))}
    for name, (x, z) in (("words", (a, b)), ("duration", duration)):
        scores = np.stack(
            [LogisticRegression(max_iter=300).fit(x, v).decision_function(z) for v in y.T], axis=1
        )
        results[name] = evaluate(test, scores)
    return results


def run(args):
    torch.set_num_threads(3)
    entries = json.loads((args.data / "manifest.json").read_text())
    counts = partitions(entries)
    args.out.mkdir(exist_ok=True, parents=True)
    train = units(args.data, entries, "train")
    if args.test:
        test = units(args.data, entries, "test")
        results = {
            "partitions": counts,
            "units": len(test[3]),
            "controls": controls(train, test),
            "runs": {},
        }
    else:
        validation = units(args.data, entries, "validation")
    for variant in args.variants:
        for seed in args.seeds:
            if not args.test:
                fit(args, variant, train, validation, seed)
                continue
            obj = torch.load(args.out / f"{variant}-{seed}.pt", weights_only=True, map_location="cpu")
            if (obj["variant"], obj["seed"], obj["labels"]) != (variant, seed, CUES):
                raise ValueError("Checkpoint does not match the experiment")
            model = UnitModel()
            model.load_state_dict(obj["weights"])
            discrete = variant not in ("continuous", "regularized-float")
            scores = predict(model.eval(), test, discrete)
            result = evaluate(test, scores)
            if discrete:
                result["usage"] = utilization(model, test[0])
            results["runs"][f"{variant}-{seed}"] = result
            print(variant, seed, round(result["macro"], 4), np.round(list(result["ap"].values()), 3))
    if args.test:
        (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DIRECTORY)
    parser.add_argument("--base", type=Path, default=Path("out/conversation/wavlm-42/scratch.pt"))
    parser.add_argument("--out", type=Path, default=Path("out/conversation/sbc/stable"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 17, 83])
    parser.add_argument(
        "--variants",
        choices=["frozen", "scratch", "continuous", "regularized", "regularized-float", "adapted"],
        nargs="+",
        default=["regularized", "adapted", "regularized-float"],
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--test", action="store_true")
    run(parser.parse_args())
