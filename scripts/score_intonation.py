import argparse
import json
from collections import defaultdict
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

import numpy as np
import parselmouth
import torch
from bridge_delivery import MODELS, load_language, one_token
from prepare_sbc import DIRECTORY, extract
from score_conversation import partitions
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train_intonation import (
    NOVEL,
    PROMPTS,
    balanced_indices,
    paired_indices,
    paired_scores,
    predict,
    prepare,
)
from train_sbc import units

from adaptive_s2s.conversation_model import JOINT_MODEL, load_conversation
from adaptive_s2s.delivery_model import RATE, pack_codes, unpack_codes


def prosody(pitch, duration):
    valid = pitch > 0
    voiced = 12 * np.log2(pitch[valid] / 150)
    if len(voiced) < 3:
        return [0.0] * 6 + [float(valid.mean()), float(np.log(duration))]
    head, middle, tail = [float(np.median(v)) for v in np.array_split(voiced, 3)]
    return [
        tail - head,
        tail - middle,
        head,
        middle,
        tail,
        float(np.std(voiced)),
        float(valid.mean()),
        float(np.log(duration)),
    ]


def selected(directory, entries, split):
    rows = []
    for m in entries:
        if m["split"] != split:
            continue
        name = m["meeting"]
        records = (directory / f"{name}.jsonl").read_text().splitlines()
        rows.extend(dict(json.loads(s), recording=name) for s in records)
    chosen = paired_indices(rows) if split == "test" else balanced_indices(rows, 74)
    return [rows[i] for i in chosen]


def measure(directory, splits):
    groups = defaultdict(list)
    for rows in splits.values():
        for row in rows:
            groups[row["recording"]].append(row)
    with (
        open_tar(directory / "SBCSAE.tar.gz", "r|gz", bufsize=524288) as files,
        ZipFile(directory / "SBCorpus.zip") as annotations,
    ):
        for entry, _, audio in extract(files, annotations):
            name = entry["meeting"]
            for r in groups[name]:
                start, end = r["start"], r["end"]
                clip = audio[round(start * RATE) : round(end * RATE)]
                pitch = parselmouth.Sound(clip, RATE).to_pitch_ac(
                    time_step=0.01, pitch_floor=65, pitch_ceiling=550
                )
                r["prosody"] = prosody(pitch.selected_array["frequency"], end - start)
            print(name, len(groups[name]), flush=True)


@torch.no_grad()
def direct(directory, entries, rows):
    model = load_conversation(JOINT_MODEL)
    x, positions, _, source = units(directory, entries, "test")
    idx = paired_indices(source)
    if any(
        (source[i]["recording"], source[i]["start"]) != (r["recording"], r["start"])
        for i, r in zip(idx, rows, strict=True)
    ):
        raise ValueError("Mismatched phrase order")
    ids = pack_codes(model.codec.encode(x[positions[idx]].float()))
    return model.unit_head.logits(unpack_codes(ids), positions[idx] != 0)[:, -1]


def key(rows):
    return [[r["recording"], r["speaker"], r["start"]] for r in rows]


def chat_prompt(row, voice, task):
    question, _, yes = PROMPTS[task]
    answers = ". or ?" if yes.strip() == "?" else "yes or no"
    return f"Words: {row['text']}\nVoice: {voice}{question}\nRespond with {answers}."


@torch.inference_mode()
def chat_scores(lm, tok, rows, fields, task):
    outputs = []
    choices = [one_token(tok, s.strip()) for s in PROMPTS[task][1:]]
    heads = lm.get_output_embeddings().weight[choices]
    for offset in range(0, len(rows), 24):
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": chat_prompt(row, field, task)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row, field in zip(rows[offset : offset + 24], fields[offset : offset + 24], strict=True)
        ]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(lm.device)
        lengths = inputs.attention_mask.sum(1) - 1
        hidden = lm.model(input_ids=inputs.input_ids, use_cache=False).last_hidden_state
        logits = torch.nn.functional.linear(
            hidden[torch.arange(len(prompts), device=lm.device), lengths], heads
        )
        outputs.append((logits[:, 1].float() - logits[:, 0].float()).cpu())
    scores = torch.cat(outputs)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite chat scores")
    return paired_scores(scores)


def chat(args, rows, head):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    output = {"pairs": key(rows), "results": {}}
    for size in MODELS:
        tok, lm = load_language(device, *MODELS[size])
        tok.padding_side = "right"
        if device == "mps":
            lm.to(torch.bfloat16)
        experiments = {
            "words": ["unknown"] * len(rows),
            "decoded": ["question" if s > 0 else "statement" for s in head],
            "oracle": ["question" if r["labels"][-1] else "statement" for r in rows],
        }
        results = {}
        for name, fields in experiments.items():
            scores = {task: chat_scores(lm, tok, rows, fields, task) for task in PROMPTS}
            scores["novel_accuracy"] = float(np.mean([scores[k]["absolute"] for k in NOVEL]))
            results[name] = scores
            print(size, name, {k: round(scores[k]["absolute"], 3) for k in PROMPTS}, flush=True)
        output["results"][size] = results
        del lm
    (args.out / "chat.json").write_text(json.dumps(output, indent=2) + "\n")


def language(args, entries, head, expected):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok, lm = load_language(device, *MODELS["0.5B"])
    if device == "mps":
        lm.to(torch.bfloat16)
    batch = prepare(args.data, entries, "test", load_conversation(JOINT_MODEL), tok)
    if key(batch[-1]) != expected:
        raise ValueError("Wrong test phrase order")
    output = {"pairs": expected, "results": {}}
    for name, labels in (("decoded", head > 0), ("oracle", batch[3])):
        fields = [" question" if v else " statement" for v in labels]
        scores = {}
        for task in PROMPTS:
            values = predict(lm, tok, None, batch, task, 1, fields=fields)
            scores[task] = paired_scores(values)
        scores["novel_accuracy"] = float(np.mean([scores[t]["absolute"] for t in NOVEL]))
        output["results"][name] = scores
        print(name, {k: round(scores[k]["absolute"], 3) for k in PROMPTS})
    (args.out / "language.json").write_text(json.dumps(output, indent=2) + "\n")


def run(args):
    torch.set_num_threads(3)
    entries = json.loads((args.data / "manifest.json").read_text())
    partitions(entries)
    splits = {s: selected(args.data, entries, s) for s in ["train", "test"]}
    features = args.out / "pitch.json"
    if not features.exists():
        measure(args.data, splits)
        features.write_text(
            json.dumps(
                {s: {"keys": key(rows), "x": [r["prosody"] for r in rows]} for s, rows in splits.items()},
                allow_nan=False,
            )
            + "\n"
        )
    stored = json.loads(features.read_text())
    if any(stored[s]["keys"] != key(rows) for s, rows in splits.items()):
        raise ValueError("Bad pitch record alignment")
    train = np.array(stored["train"]["x"])
    test = np.array(stored["test"]["x"])
    y = [r["labels"][-1] for r in splits["train"]]
    scores = make_pipeline(StandardScaler(), LogisticRegression()).fit(train, y).decision_function(test)
    head = direct(args.data, entries, splits["test"])
    report = {
        "pairs": key(splits["test"]),
        "pitch_delta": paired_scores(torch.from_numpy(test[:, 0])),
        "pitch_duration": paired_scores(torch.from_numpy(scores)),
        "direct_head": paired_scores(head),
    }
    (args.out / "controls.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "pairs"})
    if args.language:
        language(args, entries, head, report["pairs"])
    if args.chat:
        chat(args, splits["test"], head)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DIRECTORY)
    p.add_argument("--out", type=Path, default=Path("out/conversation/intonation"))
    p.add_argument("--language", action="store_true")
    p.add_argument("--chat", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args)
