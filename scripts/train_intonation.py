import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from bridge_delivery import MODELS, load_language, one_token
from prepare_sbc import DIRECTORY
from score_conversation import partitions
from torch import nn
from torch.nn import functional as F
from train_sbc import units

from adaptive_s2s.conversation_model import JOINT_MODEL, load_conversation
from adaptive_s2s.conversation_units import CUES
from adaptive_s2s.delivery_model import DIGITS, VOCAB, pack_codes, unpack_codes

NOVEL = {
    "contour": ("\nWould you mark a question contour here?", " no", " yes"),
    "mark": ("\nInsert the final punctuation mark here:", " .", " ?"),
    "inverse": ("\nDoes it lack a questioning tone?", " yes", " no"),
}
PROMPTS = {
    "train": ("\nQuestion intonation?", " no", " yes"),
    "paraphrase": ("\nDoes it sound like a question?", " no", " yes"),
    "punctuation": ("\nPunctuation:", " .", " ?"),
    **NOVEL,
}
TRAIN_FORMS = {
    "train": PROMPTS["train"],
    "tone": ("\nIs there a questioning tone?", " no", " yes"),
    "symbol": ("\nEnd the line with a symbol:", " .", " ?"),
    "negative": ("\nIs this free of question intonation?", " yes", " no"),
}


def query(name):
    return PROMPTS[name] if name in PROMPTS else TRAIN_FORMS[name]


def paired_indices(rows):
    by_words = defaultdict(lambda: ([], []))
    for i, row in enumerate(rows):
        if not row["text"] or row["speaker"] is None or any(row["labels"][:-1]):
            continue
        key = row["recording"], row["speaker"], row["text"]
        by_words[key][row["labels"][-1]].append(i)
    return [i for neg, pos in by_words.values() for pair in zip(pos, neg) for i in pair]


def balanced_indices(rows, seed):
    groups = [[], []]
    for i, row in enumerate(rows):
        if row["text"] and row["speaker"] is not None:
            groups[row["labels"][-1]].append(i)
    neg, pos = groups
    selected = np.random.default_rng(seed).choice(neg, len(pos), replace=False)
    return [i for pair in zip(pos, selected.tolist(), strict=True) for i in pair]


def paired_scores(margins):
    pos, neg = margins.reshape(-1, 2).double().T
    return {
        "pairs": len(pos),
        "ranking": float(((pos > neg).double() + (pos == neg).double() * 0.5).mean()),
        "absolute": float(((pos > 0).double() + (neg <= 0).double()).mean() / 2),
        "both": float(((pos > 0) & (neg <= 0)).double().mean()),
        "ties": int((pos == neg).sum()),
    }


class PhrasePrefix(nn.Module):
    def __init__(self, size, representation):
        super().__init__()
        if representation not in ("digits", "lookup"):
            raise ValueError("Unknown input representation")
        self.table = nn.Embedding(VOCAB, 24) if representation == "lookup" else None
        self.mapping = nn.Sequential(
            nn.Conv1d(24 if self.table else DIGITS, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(48, 48, 3, padding=1),
            nn.SiLU(),
        )
        self.aggregate = nn.Sequential(nn.Linear(144, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, size))

    def forward(self, ids, mask):
        features = self.table(ids) if self.table else unpack_codes(ids)
        m = mask.unsqueeze(-1)
        outputs = self.mapping((features * m).transpose(1, 2)).transpose(1, 2)
        last = mask.sum(1)
        summary = torch.cat(
            [
                (outputs * m).sum(1) / last[:, None],
                outputs.masked_fill(~m, -1e4).amax(1),
                outputs[torch.arange(len(ids)), last - 1],
            ],
            dim=1,
        )
        return F.layer_norm(self.aggregate(summary), (self.aggregate[-1].out_features,))


@torch.no_grad()
def prepare(directory, entries, split, audio, tok):
    if CUES[-1] != "appeal":
        raise ValueError("Expected the final target to be appeal intonation")
    features, positions, _, rows = units(directory, entries, split)
    selected = paired_indices(rows) if split == "test" else balanced_indices(rows, 74)
    examples = [rows[i] for i in selected]
    indices = positions[selected]
    ids = torch.cat([pack_codes(audio.codec.encode(features[p].float())) for p in indices.split(128)])
    targets = torch.tensor([row["labels"][-1] for row in examples])
    if targets.tolist() != [1, 0] * (len(targets) // 2):
        raise ValueError("Expected alternating positive and negative examples")
    inputs = [tok.encode("Words: " + r["text"] + "\nVoice:", add_special_tokens=False) for r in examples]
    return ids, indices != 0, inputs, targets, examples


def prompt_tokens(tok, words, query_ids, idx, fields):
    return [
        w + [one_token(tok, " unknown" if fields is None else fields[i])] + query_ids
        for w, i in zip(words, idx.tolist(), strict=True)
    ]


def read(lm, tok, prefix, batch, idx, task, scale, fields=None):
    ids, mask, prompts, _, _ = batch
    question, no, yes = query(task)
    words = [prompts[i] for i in idx.tolist()]
    query_ids = tok.encode(question, add_special_tokens=False)
    values = nn.utils.rnn.pad_sequence(
        [torch.tensor(row) for row in prompt_tokens(tok, words, query_ids, idx, fields)],
        batch_first=True,
        padding_value=tok.pad_token_id,
    ).to(lm.device)
    inputs = lm.get_input_embeddings()(values)
    offsets = torch.tensor([len(w) for w in words], device=lm.device)
    seq = torch.arange(len(words), device=lm.device)
    if prefix is not None:
        cue = prefix(ids[idx], mask[idx]) * scale
        inputs[seq, offsets] = cue.to(inputs)
    hidden = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
    heads = lm.get_output_embeddings().weight[[one_token(tok, no), one_token(tok, yes)]]
    return F.linear(hidden[seq, offsets + len(query_ids)], heads).float().cpu()


@torch.no_grad()
def predict(lm, tok, prefix, batch, task, scale, *, fields=None):
    if prefix is not None and fields is not None:
        raise ValueError("Provide only one source of voice information")
    if prefix is not None:
        prefix.eval()
    outputs = torch.cat(
        [
            read(lm, tok, prefix, batch, idx, task, scale, fields)
            for idx in torch.arange(len(batch[0])).split(32)
        ]
    )
    if not outputs.isfinite().all():
        raise ValueError("Non-finite Qwen readout")
    return outputs[:, 1] - outputs[:, 0]


def signature(args, audio):
    return {
        "codec": audio.fingerprint,
        "lm": list(MODELS[args.size]),
        "representation": args.representation,
        "seed": args.seed,
        "train_prompt": [list(q) for q in TRAIN_FORMS.values()] if args.multi else list(PROMPTS["train"]),
    }


def fit(args, audio, tok, lm, prefix, scale, entries):
    train = prepare(args.data, entries, "train", audio, tok)
    valid = prepare(args.data, entries, "validation", audio, tok)
    print("Training", len(train[0]), "validation", len(valid[0]), flush=True)
    optimizer = torch.optim.AdamW(prefix.parameters(), lr=0.002, weight_decay=0.01)
    best = float("inf")
    history = []
    forms = tuple(TRAIN_FORMS) if args.multi else ("train",)
    for epoch in range(args.epochs):
        prefix.train()
        errors = []
        for step, idx in enumerate(torch.randperm(len(train[0])).split(32)):
            optimizer.zero_grad(set_to_none=True)
            logits = read(lm, tok, prefix, train, idx, forms[step % len(forms)], scale)
            loss = F.cross_entropy(logits, train[3][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prefix.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            errors.append(float(loss.detach()))
        scores = predict(lm, tok, prefix, valid, "train", scale)
        error = float(F.binary_cross_entropy_with_logits(scores, valid[3].float()))
        history.append(
            {
                "epoch": epoch + 1,
                "train": float(np.mean(errors)),
                "val": error,
                "val_accuracy": paired_scores(scores)["absolute"],
            }
        )
        print(history[-1], flush=True)
        if error < best:
            best = error
            selected = epoch + 1
            state = {k: v.clone() for k, v in prefix.state_dict().items()}
    if any(p.grad is not None or p.requires_grad for p in lm.parameters()):
        raise ValueError("Language model must stay frozen")
    seen = torch.unique(train[0][train[1]])
    result = {
        "signature": signature(args, audio),
        "weights": state,
        "scale": scale,
        "history": history,
        "epoch": selected,
        "train": len(train[0]),
        "validation": len(valid[0]),
        "seen": seen,
    }
    torch.save(result, args.out / "adapter.pt")


def evaluate(args, audio, tok, lm, prefix, scale, entries):
    state = torch.load(args.out / "adapter.pt", weights_only=True, map_location="cpu")
    if state["signature"] != signature(args, audio):
        raise ValueError("Adapter and current models do not match")
    batch = prepare(args.data, entries, "test", audio, tok)
    ids, mask, _, _, rows = batch
    result = {k: v for k, v in state.items() if k not in ("seen", "weights")}
    if not np.isclose(state["scale"], scale, rtol=0.002):
        raise ValueError("Unexpected embedding scale")
    result.update(
        seen_ids=len(state["seen"]),
        test_ids=mask.sum().item(),
        unseen_fraction=float((~torch.isin(ids[mask], state["seen"])).float().mean()),
        speakers=len({(r["recording"], r["speaker"]) for r in rows}),
        recordings=len({r["recording"] for r in rows}),
        prompts={},
    )
    traces = []
    for task in PROMPTS:
        baseline = predict(lm, tok, None, batch, task, scale)
        if not torch.equal(baseline[::2], baseline[1::2]):
            raise ValueError("Words-only inputs must be identical within pairs")
        result["prompts"][task] = {"words": paired_scores(baseline)}
    random = predict(lm, tok, prefix, batch, "train", scale)
    result["prompts"]["train"]["untrained"] = paired_scores(random)
    prefix.load_state_dict(state["weights"])
    for task in PROMPTS:
        score = predict(lm, tok, prefix, batch, task, scale)
        result["prompts"][task]["trained"] = paired_scores(score)
        print(task, result["prompts"][task], flush=True)
        traces.append(score.tolist())
    result["duration"] = paired_scores(mask.sum(1))
    result["margins"] = dict(zip(PROMPTS, traces, strict=True))
    result["novel_accuracy"] = float(
        np.mean([result["prompts"][task]["trained"]["absolute"] for task in NOVEL])
    )
    result["pairs"] = [[r["recording"], r["speaker"], r["start"]] for r in rows]
    (args.out / "test.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main(args):
    torch.set_num_threads(3)
    entries = json.loads((args.data / "manifest.json").read_text())
    partitions(entries)
    args.out.mkdir(parents=True, exist_ok=True)
    audio = load_conversation(args.audio)
    tok, lm = load_language(args.device, *MODELS[args.size])
    if args.device == "mps":
        lm.to(torch.bfloat16)
    torch.manual_seed(args.seed)
    table = lm.get_input_embeddings().weight
    scale = table[:4096].float().std().item()
    prefix = PhrasePrefix(table.size(1), args.representation)
    runner = evaluate if args.test else fit
    runner(args, audio, tok, lm, prefix, scale, entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DIRECTORY)
    p.add_argument("--audio", type=Path, default=JOINT_MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", choices=MODELS, default="0.5B")
    p.add_argument("--representation", choices=["digits", "lookup"], default="digits")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--multi", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    main(p.parse_args())
