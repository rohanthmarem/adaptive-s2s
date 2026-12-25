import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F
from voice_note_affect import LABELS, MessageCode, fetch, load, recall, table

from adaptive_s2s.delivery_model import pack_codes, unpack_codes

TRANSCRIPTS = {
    "transcriptions.csv": (
        1329199660,
        147514,
        "58581da17104f67a6f5a06dfef544cb9663adf7786f40cf3387344c6843e327c",
    )
}
MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


@torch.inference_mode()
def embed(messages):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    encoder = AutoModel.from_pretrained(MODEL, revision=REVISION, weights_only=True).eval()
    order = np.argsort([len(t) for t in messages])
    result = []
    for idx in np.array_split(order, 64):
        inputs = tokenizer(
            ["query: " + messages[i] for i in idx],
            max_length=512,
            padding=True,
            return_tensors="pt",
            truncation=True,
        )
        mask = inputs.attention_mask.unsqueeze(2)
        features = encoder(**inputs).last_hidden_state
        pooled = (features * mask).sum(1) / mask.sum(1)
        result.append(F.normalize(pooled, p=2, dim=1))
    return torch.cat(result).numpy()[np.argsort(order)]


@torch.inference_mode()
def decode_codes(directory, raw):
    values = []
    for seed in (42, 17, 83):
        state = torch.load(directory / f"ids_{seed}.pt", weights_only=True, map_location="cpu")
        if state["labels"] != LABELS:
            raise ValueError("Unexpected rating categories")
        model = MessageCode()
        model.load_state_dict(state["weights"])
        model.eval()
        features = (
            ((torch.tensor(raw, dtype=torch.float64) - state["mean"]) / state["scale"]).float().clamp(-4, 4)
        )
        codes, _ = model(features, True)
        ids = torch.tensor(json.loads(json.dumps(pack_codes(codes).tolist())))
        values.append(model.read(unpack_codes(ids)).reshape(-1, 2, 3).softmax(2))
    return torch.stack(values).mean(0).numpy()


def shuffled(users, seed):
    rng = np.random.default_rng(seed)
    order = np.arange(len(users))
    for person in np.unique(users):
        members = rng.permutation(np.flatnonzero(users == person))
        order[members] = np.roll(members, 1)
    return order


def paired_interval(y, baseline, prediction, users):
    clusters = []
    for person in np.unique(users):
        group = users == person
        delta = (prediction == y).astype(int) - (baseline == y).astype(int)
        clusters.append([[delta[group & (y == j)].sum(), np.sum(group & (y == j))] for j in range(3)])
    sampled = np.random.default_rng(62).integers(len(clusters), size=(10000, len(clusters)))
    s = np.asarray(clusters)[sampled].sum(1)
    s = s[(s[:, :, 1] > 0).all(axis=1)]
    difference = (s[:, :, 0] / s[:, :, 1]).mean(axis=1)
    return np.quantile(difference, [0.025, 0.975]).tolist()


def analysis(features, acoustic, labels, split, users):
    train, val, test = [split == s for s in ("train", "val", "test")]
    best = -1.0
    for strength in (0.1, 1, 10, 100, 1000):
        model = LogisticRegression(C=strength, class_weight="balanced", max_iter=1000)
        model.fit(features[train], labels[train])
        valid = recall(labels[val], model.predict(features[val]))
        if valid > best:
            best = valid
            best_model = model
    text = best_model.predict_proba(features)

    def blend(weight):
        return ((1 - weight) * text + weight * acoustic).argmax(1)

    chosen = max([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1], key=lambda w: recall(labels[val], blend(w)[val]))
    y = labels[test]
    people = users[test]
    baseline = blend(0)[test]
    output = {
        "C": best_model.C,
        "selected_audio_weight": chosen,
        "text": float(recall(y, baseline)),
        "acoustic": float(recall(y, blend(1)[test])),
    }
    for key, weight in (("equal", 0.5), ("selected", chosen)):
        prediction = blend(weight)[test]
        scrambled = []
        for seed in range(300):
            moved = acoustic[test][shuffled(people, seed)]
            p = ((1 - weight) * text[test] + weight * moved).argmax(1)
            scrambled.append(recall(y, p))
        output[key] = {
            "balanced_accuracy": float(recall(y, prediction)),
            "difference": float(recall(y, prediction) - recall(y, baseline)),
            "difference_ci95": paired_interval(y, baseline, prediction, people),
            "within_speaker_shuffle_mean": float(np.mean(scrambled)),
        }
    return output


def run(args):
    torch.set_num_threads(3)
    fetch(args.data)
    fetch(args.data, TRANSCRIPTS)
    raw, y, split, people = load(args.data)
    texts = table(args.data / "transcriptions.csv")
    if set(texts) != set(table(args.data / "labels.csv")):
        raise ValueError("Inconsistent transcript IDs")
    acoustic = decode_codes(args.out, raw)
    results = {}
    for source in ("Manual", "AWS"):
        vectors = embed([texts[k][source] for k in sorted(texts)])
        results[source] = {
            name: analysis(vectors, acoustic[:, i], y[:, i], split, people) for i, name in enumerate(LABELS)
        }
        print(source, json.dumps(results[source]), flush=True)
    (args.out / "fusion.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("data/conversation/voice"))
    cli.add_argument("--out", type=Path, default=Path("out/conversation/voice"))
    run(cli.parse_args())
