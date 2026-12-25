import argparse
import csv
import hashlib
import json
import struct
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F

from adaptive_s2s.delivery_model import DIGITS, pack_codes, unpack_codes

SOURCE = "https://zenodo.org/api/records/10694370/files/emovome.zip/content"
FILES = {
    "features_eGeMAPSv02.csv": (
        83,
        756945,
        "731c032d8a3729e891aa12beb9ea936fde25ec787e16fd8fdac1bd2f71d2d08d",
    ),
    "partitions.csv": (
        1328939180,
        3589,
        "690e740663d320de81caed9007c6227e2a3f2c19309c294f1f4aa2efc12875cc",
    ),
    "labels.csv": (1329184543, 9380, "b8ddc7c508a505dc20baab9db0a97cdd32ea6f2c7c11fa1a2a06617e31886fce"),
    "participants_ids.csv": (
        1329193923,
        5737,
        "0517f077d9e2a7f29061a48069933e115ac4fe38bd377dd02b71119093b80010",
    ),
}
LABELS = {"valence": ("negative", "neutral", "positive"), "arousal": ("low", "neutral", "high")}


def fetch(directory, files=FILES):
    directory.mkdir(parents=True, exist_ok=True)
    for filename, (start, size, digest) in files.items():
        path = directory / filename
        if path.exists():
            payload = path.read_bytes()
        else:
            request = urllib.request.Request(SOURCE, headers={"Range": f"bytes={start}-{start + size - 1}"})
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206:
                    raise ValueError("Expected partial archive access")
                data = response.read(size)
            name_size, extra_size = struct.unpack_from("<HH", data, 26)
            if (
                not data.startswith(b"PK\x03\x04")
                or Path(data[30 : 30 + name_size].decode()).name != filename
            ):
                raise ValueError("Unexpected EMOVOME entry")
            payload = zlib.decompress(data[30 + name_size + extra_size :], -15)
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {filename}")
        if not path.exists():
            path.write_bytes(payload)


def table(path):
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row.pop("file_id")
            if key in rows:
                raise ValueError("Duplicate message")
            rows[key] = row
    return rows


def load(directory):
    features, parts, ratings, people = [table(directory / name) for name in FILES]
    keys = sorted(features)
    if len(keys) != 999 or not (features.keys() == parts.keys() == ratings.keys() == people.keys()):
        raise ValueError("EMOVOME messages do not match")
    x = np.asarray([list(features[key].values()) for key in keys], np.float32)
    y = np.array(
        [
            [labels.index(ratings[key][dimension + "_C"]) for dimension, labels in LABELS.items()]
            for key in keys
        ]
    )
    split = np.array([parts[key]["split"] for key in keys])
    users = np.array([people[key]["participant"] for key in keys])
    if x.shape != (999, 88) or not np.isfinite(x).all():
        raise ValueError("Expected 88 finite eGeMAPS measurements per message")
    if any(len(set(split[users == s])) != 1 for s in set(users)):
        raise ValueError("Participant overlap")
    return x, y, split, users


def recall(y, p):
    by_class = np.array([(p[y == k] == k).mean() for k in range(3)])
    return by_class.mean()


class MessageCode(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(88, DIGITS)
        self.read = nn.Linear(DIGITS, 6)

    def forward(self, x, discrete):
        codes = self.project(x).tanh()
        if discrete:
            quantized = (codes * 2).round() / 2
            codes = codes + (quantized - codes).detach()
        return codes, self.read(codes).reshape(-1, 2, 3)


def fit(x, y, train, val, seed, discrete):
    torch.manual_seed(seed)
    model = MessageCode()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.04)
    data = torch.tensor(x)
    target = torch.tensor(y[train])
    weights = torch.stack([1 / torch.bincount(t).float() for t in target.T])
    best = float("inf")
    for epoch in range(100):
        model.train()
        _, outputs = model(F.dropout(data[train], p=0.25), discrete)
        loss = sum(F.cross_entropy(outputs[:, i], target[:, i], weight=weights[i]) for i in range(2))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            model.eval()
            logits = model(data[val], discrete)[1]
            validation = sum(
                F.cross_entropy(logits[:, i], torch.tensor(y[val, i]), weight=weights[i]).item()
                for i in range(2)
            )
            if validation < best:
                best = validation
                state = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval()


def speaker_interval(truth, prediction, users):
    counts = []
    for speaker in np.unique(users):
        group = users == speaker
        counts.append(
            [
                [np.sum(group & (truth == i) & (prediction == i)), np.sum(group & (truth == i))]
                for i in range(3)
            ]
        )
    indices = np.random.default_rng(62).integers(len(counts), size=(10000, len(counts)))
    score = np.array(counts)[indices].sum(1)
    complete = (score[:, :, 1] > 0).all(axis=1)
    estimates = (score[complete, :, 0] / score[complete, :, 1]).mean(axis=1)
    return {
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "draws_with_all_classes": int(complete.sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/conversation/voice"))
    parser.add_argument("--out", type=Path, default=Path("out/conversation/voice"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    fetch(args.data)
    raw, y, split, people = load(args.data)
    train, val, test = [split == s for s in ("train", "val", "test")]
    scaler = StandardScaler().fit(raw[train])
    x = scaler.transform(raw).clip(-4, 4)
    torch.set_num_threads(1)
    predictions = {}
    svc = []
    for i in range(2):
        best = -1
        for kernel in ("linear", "rbf"):
            for c in (0.01, 0.1, 1, 10):
                candidate = make_pipeline(
                    StandardScaler(), SVC(kernel=kernel, C=c, class_weight="balanced")
                )
                candidate.fit(raw[train], y[train, i])
                score = recall(y[val, i], candidate.predict(raw[val]))
                if score > best:
                    chosen, best = candidate, score
        svc.append(chosen.predict(raw[test]))
    predictions["svm"] = np.array(svc).T
    for seed in (42, 17, 83):
        for discrete in (True, False):
            model = fit(x, y, train, val, seed, discrete)
            with torch.inference_mode():
                codes, logits = model(torch.tensor(x[test]), discrete)
                tag = ("ids" if discrete else "continuous") + f"_{seed}"
                if discrete:
                    serialized = json.dumps(pack_codes(codes).tolist())
                    ids = torch.tensor(json.loads(serialized))
                    decoded = model.read(unpack_codes(ids)).reshape(-1, 2, 3)
                    torch.testing.assert_close(logits, decoded)
                    logits = decoded
                    torch.save(
                        {
                            "weights": model.state_dict(),
                            "mean": torch.tensor(scaler.mean_),
                            "scale": torch.tensor(scaler.scale_),
                            "labels": LABELS,
                        },
                        args.out / f"{tag}.pt",
                    )
                predictions[tag] = logits.argmax(2).numpy()
    results = {}
    for i, (name, levels) in enumerate(LABELS.items()):
        truth = y[test, i]
        results[name] = {
            "labels": levels,
            "test_counts": np.bincount(truth).tolist(),
            "balanced_accuracy": {key: float(recall(truth, p[:, i])) for key, p in predictions.items()},
            "ids_42": speaker_interval(truth, predictions["ids_42"][:, i], people[test]),
        }
    results["partitions"] = {
        s: {"messages": int((split == s).sum()), "people": len(set(people[split == s]))}
        for s in np.unique(split)
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
