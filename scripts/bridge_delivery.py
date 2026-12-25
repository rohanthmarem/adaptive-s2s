import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adaptive_s2s.conversation_model import TICK, load_conversation
from adaptive_s2s.delivery_model import DIGITS, VOCAB, pack_codes, unpack_codes

MODELS = {
    "0.5B": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "1.5B": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
CLIP = 16
ANCHORS = ("laughter", "um", "none")
CHOICES = {
    "tag": ("laughter", "um or uh", "none"),
    "interpret": ("the speaker laughed", "someone said um or uh", "neither sound was heard"),
}
LETTERS = "ABC"


def select(y, words, rng):
    n = len(y) // CLIP
    clips = y[: n * CLIP].reshape(n, CLIP, 2)
    clean = [[] for _ in range(n)]
    for start, end, kind, _, text in words:
        index = int((start + end) / (2 * TICK * CLIP))
        if kind == "word" and 0 <= index < n:
            clean[index].append(text)
    counts = (clips == 1).sum(1)
    valid = (clips.min((1, 2)) >= 0) & np.array([bool(c) for c in clean])
    classes = [valid & (counts[:, i] >= 3) & (counts[:, 1 - i] == 0) for i in (0, 1)]
    classes.append(valid & (counts.sum(1) == 0))
    size = min(int(labels.sum()) for labels in classes)
    return [
        (int(index), category, " ".join(clean[index]))
        for category, mask in enumerate(classes)
        for index in rng.choice(np.flatnonzero(mask), size, replace=False)
    ]


@torch.inference_mode()
def examples(directory, model, split, seed):
    rng = np.random.default_rng(seed)
    result = []
    for row in json.loads((directory / "manifest.json").read_text()):
        if row["split"] != split:
            continue
        name = row["meeting"]
        words = map(json.loads, (directory / f"{name}.jsonl").read_text().splitlines())
        with np.load(directory / f"{name}.npz") as data:
            indices = select(data["labels"], words, rng)
            if not indices:
                print(f"{name} has no balanced triplets", flush=True)
                continue
            x = (
                np.load(directory / "wavlm" / f"{name}.npy", mmap_mode="r")
                if model.frontend == "wavlm"
                else data["x"]
            )
            values = np.stack([x[i * CLIP : (i + 1) * CLIP] for i, _, _ in indices])
        projected = model.codec.encode(torch.tensor(values, dtype=torch.float32))
        all_ids = pack_codes(projected).tolist()
        for (index, label, text), ids in zip(indices, all_ids, strict=True):
            result.append(
                {
                    "meeting": name,
                    "start": round(index * TICK * CLIP, 3),
                    "words": text,
                    "label": label,
                    "ids": ids,
                    "order": rng.permutation(3).tolist(),
                }
            )
    rng.shuffle(result)
    return result


class Prefix(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(DIGITS, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(48, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(48, 48, 3, padding=1),
            nn.SiLU(),
        )
        self.project = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, size))

    def forward(self, codes):
        x = self.features(codes.transpose(1, 2))
        return self.project(torch.cat((x.mean(2), x.amax(2)), dim=1))


def supervision(rows):
    ids = torch.tensor([r["ids"] for r in rows])
    labels = torch.tensor([r["label"] for r in rows])
    return unpack_codes(ids), labels


def fit(rows, validation, anchors, steps, seed):
    torch.manual_seed(seed)
    model = Prefix(anchors.size(1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    scale = anchors.std()
    x, y = supervision(rows)
    v, w = supervision(validation)
    best = float("inf")
    for epoch in range(steps):
        model.train()
        for idx in torch.randperm(len(x)).split(96):
            loss = F.mse_loss(model(x[idx]), anchors[y[idx]] / scale)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = F.mse_loss(model(v), anchors[w] / scale).item()
            if val < best:
                best = val
                state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval(), scale


def load_language(device, model, revision):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    settings = {"revision": revision}
    tokenizer = AutoTokenizer.from_pretrained(model, **settings)
    dtype = torch.float16 if device != "cpu" else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=dtype, **settings)
    return tokenizer, lm.eval().requires_grad_(False).to(device)


def one_token(tokenizer, word):
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected one token for {word}")
    return ids[0]


def prompt(tokenizer, row, mode, task):
    decision = "\n".join(
        f"{letter}. {CHOICES[task][index]}" for letter, index in zip(LETTERS, row["order"], strict=True)
    )
    if task == "tag":
        question = f"Log the sound annotation for this transcript.\nWords: {row['words']}\nDetected sound:@@\n\nWhich annotation matches the detected sound?\n{decision}\nAnswer with the matching letter."
    else:
        question = f"Transcript: {row['words']}\nAcoustic tag:@@\nSelect the correct interpretation of the acoustic tag.\n{decision}\nRespond with A, B or C."
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )
    start, end = chat.split("@@")
    prefix = tokenizer.encode(start, add_special_tokens=False)
    suffix = tokenizer.encode(end, add_special_tokens=False)
    if mode == "raw":
        text = " ".join(map(str, row["ids"]))
    elif mode == "oracle":
        text = ANCHORS[row["label"]]
    elif mode == "decoded":
        text = ANCHORS[row["decoded"]]
    else:
        text = "unknown"
    field = tokenizer.encode(" " + text, add_special_tokens=False)
    if mode == "new":
        field = [tokenizer.pad_token_id] * CLIP
    if mode != "raw" and mode != "new" and len(field) != 1:
        raise ValueError("Expected one slot for the acoustic embedding")
    return prefix + field + suffix, len(prefix)


@torch.no_grad()
def measure(lm, tokenizer, rows, mode, task, vectors=None, batch=24):
    device = lm.device
    options = torch.tensor([one_token(tokenizer, x) for x in LETTERS], device=device)
    heads = lm.get_output_embeddings().weight[options]
    results = []
    for begin in range(0, len(rows), batch):
        chunk = rows[begin : begin + batch]
        tokens, locations = zip(*(prompt(tokenizer, row, mode, task) for row in chunk))
        ids = nn.utils.rnn.pad_sequence(
            [torch.tensor(t) for t in tokens], batch_first=True, padding_value=tokenizer.pad_token_id
        ).to(device)
        lengths = torch.tensor(list(map(len, tokens)), device=device)
        inputs = lm.get_input_embeddings()(ids)
        indices = torch.arange(len(chunk), device=device)
        if vectors is not None:
            vectors_in_batch = vectors[begin : begin + len(chunk)].to(inputs)
            if vectors_in_batch.ndim == 2:
                vectors_in_batch = vectors_in_batch.unsqueeze(1)
            positions = torch.tensor(locations, device=device)[:, None] + torch.arange(
                vectors_in_batch.size(1), device=device
            )
            inputs[indices[:, None], positions] = vectors_in_batch
        hidden = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
        logits = F.linear(hidden[indices, lengths - 1], heads).float().cpu()
        for row, v in zip(chunk, logits, strict=True):
            results.append(int(row["order"][v.argmax().item()]))
    return np.asarray(results)


def shifted_indices(rows):
    shifted = np.arange(len(rows))
    meetings = np.array([r["meeting"] for r in rows])
    for meeting in set(meetings):
        idx = np.flatnonzero(meetings == meeting)
        shifted[idx] = np.roll(idx, 1)
    return shifted


def run(args):
    torch.set_num_threads(3)
    args.out.mkdir(exist_ok=True, parents=True)
    audio = load_conversation(args.model)
    splits = ("train", "validation") if args.split == "validation" else ("test",)
    groups = {s: examples(args.data, audio, s, 83) for s in splits}
    print({name: len(group) for name, group in groups.items()}, flush=True)
    model_id, revision = MODELS[args.size]
    tok, lm = load_language(args.device, model_id, revision)
    anchor_ids = [one_token(tok, " " + a) for a in ANCHORS]
    anchors = lm.get_input_embeddings().weight[anchor_ids].float().cpu()
    if args.split == "validation":
        bridge, scale = fit(groups["train"], groups["validation"], anchors, 36, 42)
        torch.save(
            {
                "weights": bridge.state_dict(),
                "scale": scale,
                "fingerprint": audio.fingerprint,
                "model": model_id,
                "revision": revision,
            },
            args.out / "prefix.pt",
        )
    else:
        obj = torch.load(args.out / "prefix.pt", map_location="cpu", weights_only=True)
        if (obj["fingerprint"], obj["model"], obj["revision"]) != (audio.fingerprint, model_id, revision):
            raise ValueError("Adapter and model do not match")
        bridge = Prefix(anchors.size(1))
        bridge.load_state_dict(obj["weights"])
        bridge.eval()
        scale = obj["scale"]
    rows = groups[args.split]
    x, y = supervision(rows)
    with torch.no_grad():
        vectors = bridge(x) * scale
        nearest = torch.cdist(vectors, anchors).argmin(1).numpy()
    print("nearest", float(np.mean(nearest == y.numpy())), flush=True)
    for row, category in zip(rows, nearest, strict=True):
        row["decoded"] = int(category)
    generator = torch.Generator().manual_seed(992)
    random_table = (
        torch.randn((VOCAB, anchors.shape[1]), generator=generator)
        * lm.get_input_embeddings().weight[:4096].float().std().item()
    )
    untrained = random_table[torch.tensor([r["ids"] for r in rows])]
    controls = {
        "words": None,
        "raw": None,
        "new": untrained,
        "decoded": None,
        "prefix": vectors,
        "shuffled": vectors[shifted_indices(rows)],
        "oracle": None,
    }
    summary = {
        "task": args.task,
        "model": model_id,
        "samples": len(rows),
        "anchor_accuracy": float(np.mean(nearest == y.numpy())),
        "results": {},
    }
    for mode, soft in controls.items():
        p = measure(lm, tok, rows, mode, args.task, soft)
        correct = p == y.numpy()
        summary["results"][mode] = {
            "accuracy": float(correct.mean()),
            "hits": int(correct.sum()),
            "by_class": {label: float(correct[y.numpy() == i].mean()) for i, label in enumerate(ANCHORS)},
        }
        print(mode, summary["results"][mode], flush=True)
        for row, answer in zip(rows, p, strict=True):
            row.setdefault("answers", {})[mode] = int(answer)
    (args.out / f"{args.split}.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / f"{args.split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("data/conversation"))
    cli.add_argument("--model", type=Path, default=Path("out/conversation/wavlm-42/scratch.pt"))
    cli.add_argument("--out", type=Path, default=Path("out/conversation/language"))
    cli.add_argument("--size", choices=MODELS, default="1.5B")
    cli.add_argument("--task", choices=CHOICES, default="interpret")
    cli.add_argument("--split", choices=["validation", "test"], default="validation")
    cli.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    run(cli.parse_args())
