import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from bridge_delivery import ANCHORS, MODELS, Prefix, load_language, one_token
from torch import nn
from torch.nn import functional as F

from adaptive_s2s.conversation_model import load_conversation
from adaptive_s2s.delivery_model import unpack_codes


def pair(rows):
    groups = defaultdict(lambda: [[], [], []])
    for row in rows:
        groups[row["meeting"]][row["label"]].append(row)
    rng = np.random.default_rng(421)
    result = []
    for classes in groups.values():
        for label in (0, 1):
            controls = rng.permutation(len(classes[2]))
            for index, positive in zip(controls, classes[label], strict=True):
                control = classes[2][index]
                items = [positive, control]
                slot = int(rng.integers(2))
                if slot:
                    items.reverse()
                result.append((items, label, slot))
    return result


def question(tokenizer, example):
    items, label, _ = example
    target = "someone laughing" if label == 0 else "a filled pause (someone saying um or uh)"
    message = f'A. Words "{items[0]["words"]}"\nSound:@@\nB. Words "{items[1]["words"]}"\nSound:@@\nWhich excerpt should I replay to hear {target}? Answer with A or B.'
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
    )
    left, mid, right = chat.split("@@")
    tokens = []
    slots = []
    for part in (left, mid):
        tokens.extend(tokenizer.encode(part, add_special_tokens=False))
        slots.append(len(tokens))
        tokens.append(one_token(tokenizer, " unknown"))
    tokens.extend(tokenizer.encode(right, add_special_tokens=False))
    return torch.tensor(tokens), slots


@torch.inference_mode()
def query(tokenizer, lm, examples, bridge, scale):
    anchors = (
        lm.get_input_embeddings().weight[[one_token(tokenizer, " " + a) for a in ANCHORS]].float().cpu()
    )
    heads = lm.get_output_embeddings().weight[[one_token(tokenizer, a) for a in "AB"]]
    modes = ("words", "decoded", "prefix", "oracle")
    guesses = defaultdict(list)
    encoded = [question(tokenizer, ex) for ex in examples]
    batch = 24
    for offset in range(0, len(examples), batch):
        group = examples[offset : offset + batch]
        ids, slots = zip(*encoded[offset : offset + batch])
        inputs = nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=tokenizer.pad_token_id).to(
            lm.device
        )
        lengths = torch.tensor([len(seq) for seq in ids], device=lm.device)
        z = lm.get_input_embeddings()(inputs)
        positions = torch.tensor(slots, device=lm.device)
        index = torch.arange(len(group), device=lm.device)
        codes = torch.tensor([row["ids"] for items, _, _ in group for row in items])
        vectors = bridge(unpack_codes(codes)) * scale
        nearest = torch.cdist(vectors, anchors).argmin(1)
        oracle = torch.tensor([row["label"] for items, _, _ in group for row in items])
        signals = {"words": None, "decoded": anchors[nearest], "prefix": vectors, "oracle": anchors[oracle]}
        for mode in modes:
            for swap in (False, True):
                if mode == "words" and swap:
                    continue
                values = z.clone()
                if signals[mode] is not None:
                    signal = signals[mode].reshape(len(group), 2, -1)
                    values[index[:, None], positions] = (signal.flip(1) if swap else signal).to(z)
                states = lm.model(inputs_embeds=values, use_cache=False).last_hidden_state
                logits = F.linear(states[index, lengths - 1], heads).float().cpu()
                guesses[mode, swap].extend(logits.argmax(1).tolist())
        if offset % 240 == 0:
            print(offset + len(group), len(examples), flush=True)
    answers = np.array([slot for _, _, slot in examples])
    labels = np.array([label for _, label, _ in examples])
    results = {}
    for mode in modes:
        original = np.array(guesses[mode, False])
        swapped = np.array(guesses[mode, mode != "words"])
        results[mode] = {}
        for name, mask in [("all", labels >= 0), ("laugh", labels == 0), ("filler", labels == 1)]:
            correct = original[mask] == answers[mask]
            moved = swapped[mask] != answers[mask]
            results[mode][name] = {
                "examples": int(mask.sum()),
                "natural": float(correct.mean()),
                "swapped": float(moved.mean()),
                "both": float((correct & moved).mean()),
                "flipped": float((original[mask] != swapped[mask]).mean()),
            }
    return results


def run(args):
    torch.set_num_threads(3)
    model_id, revision = MODELS["1.5B"]
    tokenizer, lm = load_language(args.device, model_id, revision)
    obj = torch.load(args.model / "prefix.pt", weights_only=True, map_location="cpu")
    if (obj["model"], obj["revision"], obj["fingerprint"]) != (
        model_id,
        revision,
        load_conversation().fingerprint,
    ):
        raise ValueError("Adapter mismatch")
    bridge = Prefix(lm.get_input_embeddings().weight.size(1))
    bridge.load_state_dict(obj["weights"])
    for directory in args.data:
        rows = [json.loads(s) for s in (directory / f"{args.split}.jsonl").read_text().splitlines()]
        result = query(tokenizer, lm, pair(rows), bridge.eval(), obj["scale"])
        (directory / f"grounding-{args.split}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(directory, {k: r["all"] for k, r in result.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("out/conversation/lm-1.5B-interpret"))
    p.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[Path("out/conversation/lm-1.5B-interpret"), Path("out/conversation/lm-icsi")],
    )
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    run(p.parse_args())
