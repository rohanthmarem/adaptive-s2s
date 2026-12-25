import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s.audio import load_audio
from adaptive_s2s.delivery_model import (
    LABELS,
    RATE,
    DeliveryModel,
    acoustic_frames,
    blocks,
    load_model,
    pack_codes,
    unpack_codes,
)

TEST_SENTENCES = {"TIE", "DFA", "IWW"}


def split(rows):
    others = sorted({r["speaker"] for r in rows} - {"1001"})
    speakers = np.random.default_rng(42).permutation(others)
    test = {"1001", *speakers[:19]}
    val = set(speakers[19:29])
    groups = {"train": [], "validation": [], "test": []}
    for row in rows:
        speaker = row["speaker"]
        if row["sentence"] in TEST_SENTENCES:
            if speaker in test:
                groups["test"].append(row)
        elif speaker not in test:
            groups["validation" if speaker in val else "train"].append(row)
    return groups


def extract(row):
    audio, rate = load_audio(row["path"])
    if rate != RATE:
        raise ValueError(row["path"])
    return blocks(acoustic_frames(audio)[0])


def batch(samples, rows):
    x = pad_sequence([torch.from_numpy(s) for s in samples], batch_first=True)
    mask = torch.arange(x.size(1)) < torch.tensor([len(s) for s in samples])[:, None]
    votes = torch.tensor([row["votes"] for row in rows], dtype=torch.float32)
    return x, mask, votes / votes.sum(1, keepdim=True)


def fit(train, validation, seed, epochs, discrete):
    torch.manual_seed(seed)
    model = DeliveryModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best_loss = float("inf")
    curve = []
    for epoch in range(epochs):
        model.train()
        for indices in torch.randperm(len(train[0])).split(96):
            x, mask, targets = (t[indices] for t in train)
            codes = model.encode(x, discrete=discrete)
            predicted = model.decode(codes, mask)
            error = (model.reconstruct(codes) - x.mean(2)).square()
            reconstruction = error[..., :-5].mean(-1) + error[..., -5:].mean(-1)
            loss = F.cross_entropy(predicted, targets) + 0.25 * reconstruction[mask].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            x, mask, targets = validation
            predicted = model.decode(model.encode(x, discrete=discrete), mask)
            score = F.cross_entropy(predicted, targets).item()
        curve.append(score)
        if score < best_loss:
            best_loss = score
            best = copy.deepcopy(model)
        if epoch % 5 == 0:
            print(f"seed={seed} discrete={discrete} epoch={epoch + 1} validation={score:.4f}", flush=True)
    return best, curve


def metrics(rows, truth, discrete, continuous, prior):
    speakers = np.array([r["speaker"] for r in rows])
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault((row["speaker"], row["sentence"]), []).append(i)
    unique = (truth == truth.max(1, keepdims=True)).sum(1) == 1
    winner = truth.argmax(1)

    def loss(scores):
        return -(truth * np.log(np.maximum(scores, 1e-12))).sum(1)

    def summarize(scores):
        pred = scores.argmax(1)
        return {
            "cross_entropy_nats": float(loss(scores).mean()),
            "correct_unique": int((pred[unique] == winner[unique]).sum()),
            "per_label": {
                label: [
                    int(((pred == i) & (winner == i) & unique).sum()),
                    int(((winner == i) & unique).sum()),
                ]
                for i, label in enumerate(LABELS)
            },
        }

    shuffled_loss = np.zeros(len(rows))
    shuffled_correct = 0
    for indices in groups.values():
        predictions = discrete[indices]
        shuffled_loss[indices] = -(truth[indices] * np.log(predictions).mean(0)).sum(1)
        selected = winner[indices][unique[indices]]
        shuffled_correct += (selected[:, None] == predictions.argmax(1)).mean(1).sum()

    def improvement(baseline):
        delta = baseline - loss(discrete)
        by_speaker = np.array(
            [[delta[speakers == s].sum(), (speakers == s).sum()] for s in np.unique(speakers)]
        )
        indices = np.random.default_rng(17).integers(len(by_speaker), size=(10000, len(by_speaker)))
        total, count = by_speaker[indices].sum(1).T
        return {
            "mean": float(delta.mean()),
            "speaker_ci95": np.quantile(total / count, [0.025, 0.975]).tolist(),
        }

    return {
        "clips": len(rows),
        "unique_winners": int(unique.sum()),
        "tokens": summarize(discrete),
        "continuous": summarize(continuous),
        "training_prior": summarize(prior),
        "within_speaker_sentence_shuffle": {
            "cross_entropy_nats": float(shuffled_loss.mean()),
            "expected_correct_unique": float(shuffled_correct),
        },
        "gain_over_shuffle_nats": improvement(shuffled_loss),
        "gain_over_prior_nats": improvement(loss(prior)),
        "gain_over_continuous_nats": improvement(loss(continuous)),
    }


@torch.inference_mode()
def evaluate(rows, data, model, continuous, prior, out):
    x, mask, targets = data
    codes = model.encode(x)
    ids = pack_codes(codes)
    decoded = unpack_codes(ids)
    torch.testing.assert_close(decoded, codes)
    predicted = model.decode(decoded, mask).softmax(1)
    scores = []
    with (out / "heldout.jsonl").open("w") as report:
        for row, seq, valid in zip(rows, ids, mask, strict=True):
            tokens = json.loads(json.dumps(seq[valid].tolist()))
            reading = model.predict(tokens)
            scores.append(list(reading.values()))
            print(json.dumps({**row, "ids": tokens, "predicted": reading}), file=report)
    torch.testing.assert_close(torch.tensor(scores), predicted)
    reference = continuous.decode(continuous.encode(x, discrete=False), mask).softmax(1)
    result = metrics(
        rows, targets.numpy(), np.array(scores), reference.numpy(), prior.expand_as(targets).numpy()
    )
    result["distinct_test_ids"] = int(ids[mask].unique().numel())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/delivery/manifest.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("out/delivery"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    groups = split(rows)
    summary = {
        name: {
            "clips": len(group),
            "speakers": sorted({r["speaker"] for r in group}),
            "sentences": sorted({r["sentence"] for r in group}),
        }
        for name, group in groups.items()
    }
    print({name: len(group) for name, group in groups.items()}, flush=True)
    with ProcessPoolExecutor(4) as workers:
        data = {
            name: batch(list(workers.map(extract, group, chunksize=20)), group)
            for name, group in groups.items()
        }
    curves = {}
    for name, discrete in (("model", True), ("continuous", False)):
        fitted, curves[name] = fit(data["train"], data["validation"], args.seed, args.epochs, discrete)
        torch.save(fitted.state_dict(), args.out / f"{name}.pt")
    model = load_model(args.out / "model.pt")
    continuous = load_model(args.out / "continuous.pt")
    result = evaluate(groups["test"], data["test"], model, continuous, data["train"][2].mean(0), args.out)
    print(json.dumps(result, indent=2))
    result.update(split=summary, validation_curves=curves, seed=args.seed, model_sha256=model.fingerprint)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
