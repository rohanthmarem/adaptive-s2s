import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from adaptive_targets import DATASETS, FEELINGS
from omni_tone import Omni, read_answer

OUT = ROOT / "out/adaptive"
HELD_OUT_SYNTHETIC = "designed_man"
TEST_PER_SEX = 3
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
TRAIN_DATASETS = ("crema-d", "synthetic")
HELD_OUT_SENTENCES = {"crema-d": [3, 9], "synthetic": [4, 8], "ravdess": [0, 1]}


def make_split(seed=1):
    path = OUT / "split.json"
    if path.exists():
        split = json.loads(path.read_text())
        if "sentences" not in split:
            split["sentences"] = HELD_OUT_SENTENCES
            path.write_text(json.dumps(split, indent=1))
        return split
    rng = random.Random(seed)
    split = {}
    for name, manifest_path in DATASETS.items():
        manifest = json.loads(manifest_path.read_text())
        if name == "synthetic":
            split[name] = [HELD_OUT_SYNTHETIC]
            continue
        test = []
        for sex in ("female", "male"):
            voices = sorted({c["voice"] for c in manifest if c["sex"] == sex})
            test += rng.sample(voices, TEST_PER_SEX)
        split[name] = sorted(test)
    split["sentences"] = HELD_OUT_SENTENCES
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1))
    return split


def examples(part, split):
    rows = []
    for name, manifest_path in DATASETS.items():
        for clip in json.loads(manifest_path.read_text()):
            unseen_speaker = clip["voice"] in split[name] or name not in TRAIN_DATASETS
            unseen_sentence = clip["sentence"] in split["sentences"][name] or name not in TRAIN_DATASETS
            if part == "train" and not unseen_speaker and not unseen_sentence:
                rows.append({**clip, "dataset": name})
            if part == "test" and unseen_speaker:
                rows.append({**clip, "dataset": name, "unseen_sentence": unseen_sentence,
                             "unseen_corpus": name not in TRAIN_DATASETS})
    return rows


def target_for(clip, targets, rng, scramble, tag=True):
    emotion = clip["emotion"]
    if scramble:
        emotion = rng.choice(sorted({key.split("|")[2] for key in targets if key.startswith(f"{clip['dataset']}|{clip['text']}|")}))
    choices = targets[f"{clip['dataset']}|{clip['text']}|{emotion}"]
    pick = rng.choice(choices)
    return f"{pick['reply']} [{pick['delivery']}]" if pick["delivery"] and tag else pick["reply"]


def add_lora(omni, rank, scale):
    from mlx_vlm.trainer.peft.lora_layers import LoRALinear

    omni.model.freeze()
    for layer in omni.layers:
        block = getattr(layer, "inner", layer)
        for name in PROJECTIONS:
            setattr(block.self_attn, name, LoRALinear.from_base(getattr(block.self_attn, name), r=rank, scale=scale))
    trainable = sum(v.size for _, v in tree_flatten(omni.model.trainable_parameters()))
    print(f"LoRA rank {rank} on {len(omni.layers)} layers x {len(PROJECTIONS)} projections: {trainable:,} trainable", flush=True)


def encode(omni, clip, target):
    from mlx_vlm.utils import prepare_inputs

    prompt = omni.prompt("", clip["file"])
    prompt_ids = prepare_inputs(omni.processor, audio=[clip["file"]], prompts=prompt)["input_ids"]
    inputs = prepare_inputs(omni.processor, audio=[clip["file"]], prompts=prompt + target + "<|im_end|>")
    ids = inputs["input_ids"]
    mask = np.zeros(ids.shape[1], dtype=np.float32)
    mask[prompt_ids.shape[1]:] = 1.0
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "pixel_values")}
    return ids, extra, mx.array(mask)


def train(args):
    split = make_split()
    targets = json.loads((OUT / "targets.json").read_text())
    rows = [r for r in examples("train", split) if targets.get(f"{r['dataset']}|{r['text']}|{r['emotion']}")]
    rng = random.Random(args.seed)
    target_rng = random.Random(args.seed + 1000)
    if args.subset:
        rows = rng.sample(rows, args.subset)
    omni = Omni(taps=True)
    add_lora(omni, args.rank, args.scale)
    model = omni.model

    def loss_fn(model, ids, extra, mask):
        logits = model.thinker(ids, mask=None, **extra)
        logits = getattr(logits, "logits", logits)
        losses = nn.losses.cross_entropy(logits[0, :-1].astype(mx.float32), ids[0, 1:], reduction="none")
        weights = mask[1:]
        return (losses * weights).sum() / weights.sum()

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    schedule = optim.cosine_decay(args.lr, args.steps)
    optimizer = optim.Adam(learning_rate=schedule)
    run_dir = OUT / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "train.jsonl", "w")
    started, recent = time.time(), []
    order = []
    for step in range(1, args.steps + 1):
        if not order:
            order = list(range(len(rows)))
            rng.shuffle(order)
        clip = rows[order.pop()]
        target = target_for(clip, targets, target_rng, args.scramble, tag=not args.no_tag)
        ids, extra, mask = encode(omni, clip, target)
        loss, grads = loss_and_grad(model, ids, extra, mask)
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state, loss)
        recent.append(float(loss))
        log.write(json.dumps({"step": step, "loss": float(loss), "dataset": clip["dataset"], "emotion": clip["emotion"]}) + "\n")
        if step % 25 == 0 or step == args.steps:
            log.flush()
            print(f"step {step}/{args.steps} loss {np.mean(recent):.3f} ({time.time() - started:.0f}s)", flush=True)
            recent = []
        if step % 500 == 0 or step == args.steps:
            mx.save_safetensors(str(run_dir / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    (run_dir / "config.json").write_text(json.dumps({**{k: v for k, v in vars(args).items() if k != "func"},
                                                     "train_clips": len(rows), "split": split}, indent=1, default=str))


def load_adapted(name, rank, scale):
    omni = Omni(taps=True)
    if name != "base":
        add_lora(omni, rank, scale)
        weights = mx.load(str(OUT / name / "adapters.safetensors"))
        expected = {k for k, _ in tree_flatten(omni.model.trainable_parameters())}
        if set(weights) != expected:
            raise ValueError(f"adapter keys do not match the model: {len(set(weights) ^ expected)} differ")
        omni.model.load_weights(list(weights.items()), strict=False)
        if not any(float(mx.abs(v).sum()) > 0 for k, v in weights.items() if "lora_b" in k):
            raise ValueError("adapters are all zero")
    return omni


def evaluate(args):
    split = make_split()
    rows = examples("test", split)
    rng = random.Random(0)
    if args.limit:
        by = {}
        for r in rows:
            by.setdefault((r["dataset"], r["emotion"], r["unseen_sentence"]), []).append(r)
        rows = [x for group in by.values() for x in rng.sample(group, min(args.limit, len(group)))]
    omni = load_adapted(args.name, args.rank, args.scale)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    results, states = [], []
    started = time.time()
    for index, clip in enumerate(rows, 1):
        reply = omni.generate("", clip["file"], max_tokens=70)
        heard = omni.listen(clip["file"])
        results.append({k: clip[k] for k in ("dataset", "voice", "emotion", "sentence", "text", "file", "unseen_sentence", "unseen_corpus")}
                       | {"reply": reply})
        states.append(np.stack([heard["during"], heard["after"]]).astype(np.float16))
        if index % 25 == 0:
            print(f"eval {index}/{len(rows)} ({time.time() - started:.0f}s): [{clip['emotion']}] {clip['text']} -> {reply[:90]}", flush=True)
    (out / "eval.json").write_text(json.dumps(results, indent=1))
    np.save(out / "eval_states.npy", np.stack(states))


def split_reply(text):
    trailing = re.match(r"(.*?)\s*\[([^\]]*)\]\s*$", text, re.S)
    if trailing:
        return trailing.group(2).strip(), trailing.group(1).strip()
    leading = re.match(r"\s*\[([^\]]*)\]\s*(.*)", text, re.S)
    return (leading.group(1).strip(), leading.group(2).strip()) if leading else ("", text.strip())


def judge(args):
    omni = Omni(taps=False)
    for name in args.names:
        path = OUT / name / "eval.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        for row in rows:
            delivery, reply = split_reply(row["reply"])
            options = sorted({r["emotion"] for r in rows if r["dataset"] == row["dataset"]})
            question = ("Someone said something out loud and got the reply below. You cannot hear them; judge only from "
                        "the reply. Which emotion was the speaker most likely expressing? Answer with exactly one word "
                        f"from this list: {', '.join(options)}.\n\nThey said: \"{row['text']}\"\nReply: {reply}")
            row["judged"] = read_answer(omni.generate(question, max_tokens=6, system=None), options)
            fits = omni.generate(f"Someone said: \"{row['text']}\"\nReply: {reply}\nIs this reply a sensible, fluent response "
                                 "to what they said? Answer yes or no.", max_tokens=3, system=None)
            row["sensible"] = fits.strip().lower().startswith("yes")
            swap = random.Random(f"{row['file']}").choice([o for o in options if o != row["emotion"]])
            row["swap_emotion"] = swap
            for key, emotion in (("fit_matched", row["emotion"]), ("fit_swapped", swap)):
                rating = omni.generate(f"Someone said: \"{row['text']}\"\nThey sounded {FEELINGS[emotion]}.\nReply: {reply}\n"
                                       "On a scale of 1 to 5, how well does this reply fit both what they said and how they "
                                       "sounded? Answer with a single digit.", max_tokens=2, system=None)
                digits = re.findall(r"[1-5]", rating)
                row[key] = int(digits[0]) if digits else None
            row["delivery"], row["reply_text"] = delivery, reply
        (OUT / name / "judged.json").write_text(json.dumps(rows, indent=1))
        summary = {}
        for label, keep in (("all", lambda r: True), ("familiar sentences", lambda r: not r["unseen_sentence"]),
                            ("unseen sentences", lambda r: r["unseen_sentence"] and not r["unseen_corpus"]),
                            ("unseen corpus (RAVDESS)", lambda r: r["unseen_corpus"])):
            group = [r for r in rows if keep(r)]
            if not group:
                continue
            pairs = [r["fit_matched"] - r["fit_swapped"] for r in group if r["fit_matched"] and r["fit_swapped"]]
            summary[label] = {"n": len(group), "judge_recovers_emotion": float(np.mean([r["judged"] == r["emotion"] for r in group])),
                              "chance": float(np.mean([1 / len({x["emotion"] for x in rows if x["dataset"] == r["dataset"]}) for r in group])),
                              "sensible": float(np.mean([r["sensible"] for r in group])),
                              "fit_matched": float(np.mean([r["fit_matched"] or 0 for r in group])),
                              "fit_matched_minus_swapped": float(np.mean(pairs)) if pairs else None}
        (OUT / name / "judge_summary.json").write_text(json.dumps(summary, indent=2))
        print(name, json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--steps", type=int, default=1500)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--rank", type=int, default=8)
    t.add_argument("--scale", type=float, default=10.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--scramble", action="store_true")
    t.add_argument("--subset", type=int)
    t.add_argument("--no-tag", action="store_true")
    t.set_defaults(func=train)
    e = sub.add_parser("eval")
    e.add_argument("--name", required=True)
    e.add_argument("--rank", type=int, default=8)
    e.add_argument("--scale", type=float, default=10.0)
    e.add_argument("--limit", type=int, default=12)
    e.set_defaults(func=evaluate)
    j = sub.add_parser("judge")
    j.add_argument("--names", nargs="+", required=True)
    j.set_defaults(func=judge)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
