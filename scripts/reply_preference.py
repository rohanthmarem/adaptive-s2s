import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from omni_lora import OUT, examples, load_adapted, make_split


def target_logprob(omni, ids, extra, start):
    logits = omni.model.thinker(ids, mask=None, **extra)
    logits = getattr(logits, "logits", logits)[0, :-1].astype(mx.float32)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    picked = mx.take_along_axis(logprobs, ids[0, 1:, None], axis=-1)[:, 0]
    mx.eval(picked)
    values = np.array(picked)[start - 1:]
    return float(values.sum()), len(values)


def score(omni, prompt, audio, reply):
    from mlx_vlm.utils import prepare_inputs

    kwargs = {"audio": [audio]} if audio else {}
    start = prepare_inputs(omni.processor, prompts=prompt, **kwargs)["input_ids"].shape[1]
    inputs = prepare_inputs(omni.processor, prompts=prompt + reply + "<|im_end|>", **kwargs)
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "pixel_values")}
    return target_logprob(omni, inputs["input_ids"], extra, start)


def run(args):
    targets = json.loads((OUT / "targets.json").read_text())
    rows = [r for r in examples("test", make_split()) if r["dataset"] in args.datasets]
    if args.per_group:
        import random

        rng, groups = random.Random(0), {}
        for r in rows:
            groups.setdefault((r["dataset"], r["emotion"], r["unseen_sentence"]), []).append(r)
        rows = [x for g in groups.values() for x in rng.sample(g, min(args.per_group, len(g)))]
    omni = load_adapted(args.name, args.rank, args.scale)
    text_cache, results = {}, []
    started = time.time()
    for index, clip in enumerate(rows, 1):
        options = sorted({k.split("|")[2] for k in targets if k.startswith(f"{clip['dataset']}|{clip['text']}|")})
        candidates = {e: targets[f"{clip['dataset']}|{clip['text']}|{e}"][0]["reply"] for e in options}
        audio_scores, text_scores = {}, {}
        for emotion, reply in candidates.items():
            total, count = score(omni, omni.prompt("", clip["file"]), clip["file"], reply)
            audio_scores[emotion] = total / count
            key = (clip["dataset"], clip["text"], emotion)
            if key not in text_cache:
                total, count = score(omni, omni.prompt(clip["text"], None), None, reply)
                text_cache[key] = total / count
            text_scores[emotion] = text_cache[key]
        results.append({k: clip[k] for k in ("dataset", "voice", "emotion", "sentence", "unseen_sentence", "unseen_corpus")}
                       | {"audio": audio_scores, "text": text_scores})
        if index % 50 == 0:
            print(f"{index}/{len(rows)} ({time.time() - started:.0f}s)", flush=True)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "reply_preference.json").write_text(json.dumps(results, indent=1))
    summarise(args)


def summarise(args):
    rows = json.loads((OUT / args.name / "reply_preference.json").read_text())
    report = {}
    for label, keep in (("all", lambda r: True), ("familiar sentences", lambda r: not r["unseen_sentence"]),
                        ("unseen sentences", lambda r: r["unseen_sentence"] and not r["unseen_corpus"]),
                        ("unseen corpus", lambda r: r["unseen_corpus"])):
        group = [r for r in rows if keep(r)]
        if not group:
            continue
        def accuracy(fn):
            return float(np.mean([max(r["audio"], key=lambda e: fn(r, e)) == r["emotion"] for r in group]))
        report[label] = {
            "n": len(group),
            "chance": float(np.mean([1 / len(r["audio"]) for r in group])),
            "audio_prefers_matched_reply": accuracy(lambda r, e: r["audio"][e]),
            "words_only_prefers_matched_reply": accuracy(lambda r, e: r["text"][e]),
            "audio_minus_words": accuracy(lambda r, e: r["audio"][e] - r["text"][e]),
        }
    (OUT / args.name / "reply_preference_summary.json").write_text(json.dumps(report, indent=2))
    print(args.name, json.dumps(report, indent=1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="base")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float, default=10.0)
    parser.add_argument("--datasets", nargs="+", default=["crema-d", "synthetic", "ravdess"])
    parser.add_argument("--summarise", action="store_true")
    parser.add_argument("--per-group", type=int)
    args = parser.parse_args()
    summarise(args) if args.summarise else run(args)


if __name__ == "__main__":
    main()
