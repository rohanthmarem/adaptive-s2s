import argparse
import json
from pathlib import Path

import numpy as np
import torch
from bridge_delivery import (
    ANCHORS,
    MODELS,
    Prefix,
    examples,
    fit,
    load_language,
    measure,
    one_token,
    supervision,
)

from adaptive_s2s.conversation_model import load_conversation


def subset(rows, n, seed):
    sample = []
    rng = np.random.default_rng(seed)
    for category in range(len(ANCHORS)):
        group = [row for row in rows if row["label"] == category]
        sample.extend(group[i] for i in rng.choice(len(group), n, replace=False))
    rng.shuffle(sample)
    return sample


@torch.inference_mode()
def nearest(encoder, scale, x, anchors, y):
    z = encoder(x) * scale
    pred = torch.cdist(z, anchors).argmin(1)
    return float((y == pred).float().mean()), z


def run(args):
    torch.set_num_threads(3)
    model = load_conversation(args.out / "42.pt")
    old = load_conversation(args.base)
    source = torch.load(args.previous / "prefix.pt", map_location="cpu", weights_only=True)
    lm_id, revision = MODELS["1.5B"]
    if (source["model"], source["revision"], source["fingerprint"]) != (lm_id, revision, old.fingerprint):
        raise ValueError("Expected a known baseline adapter")
    if model.fingerprint == old.fingerprint:
        raise ValueError("This diagnostic requires a different codec")
    tokenizer, lm = load_language(args.device, lm_id, revision)
    anchors = (
        lm.get_input_embeddings().weight[[one_token(tokenizer, " " + s) for s in ANCHORS]].float().cpu()
    )
    previous = Prefix(anchors.size(1))
    previous.load_state_dict(source["weights"])
    previous.eval()
    train, val, test = [examples(args.data, model, split, 83) for split in ("train", "validation", "test")]
    baseline = [json.loads(s) for s in (args.previous / "test.jsonl").read_text().splitlines()]
    for a, b in zip(baseline, test, strict=True):
        if any(a[k] != b[k] for k in ("label", "words", "order", "meeting", "start")):
            raise ValueError("The test clips and prompts must be identical")
    x, y = supervision(test)
    same = float((supervision(baseline)[0] == x).all(2).float().mean())
    result = {
        "clips": len(test),
        "train": len(train),
        "validation": len(val),
        "original": old.fingerprint,
        "new": model.fingerprint,
        "same_ids": same,
        "ablations": {},
    }
    fresh, scale = fit(train, val, anchors, 36, 42)
    torch.save(
        {
            "weights": fresh.state_dict(),
            "scale": scale,
            "fingerprint": model.fingerprint,
            "model": lm_id,
            "revision": revision,
        },
        args.out / "prefix.pt",
    )
    for name, net, s in (("stale", previous, source["scale"]), ("realigned", fresh, scale)):
        direct, z = nearest(net, s, x, anchors, y)
        guess = measure(lm, tokenizer, test, "prefix", "interpret", z)
        result[name] = {
            "nearest_anchor": direct,
            "hits": int(np.sum(guess == y.numpy())),
            "accuracy": float(np.mean(guess == y.numpy())),
        }
        print(name, result[name], flush=True)
    for total in (8, 32, 128, 512):
        by_seed = []
        for seed in (42, 17, 83):
            group = subset(train, total, seed)
            net, s = fit(group, val, anchors, 36, seed)
            by_seed.append(nearest(net, s, x, anchors, y)[0])
        result["ablations"][str(total * 3)] = by_seed
        print(total * 3, by_seed, flush=True)
    (args.out / "compatibility.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("out/conversation/wavlm-42/scratch.pt"))
    parser.add_argument("--previous", type=Path, default=Path("out/conversation/lm-1.5B-interpret"))
    parser.add_argument("--data", type=Path, default=Path("data/conversation"))
    parser.add_argument("--out", type=Path, default=Path("out/conversation/joint"))
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    run(parser.parse_args())
