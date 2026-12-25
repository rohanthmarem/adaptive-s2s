import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from omni_lora import make_split
from omni_tone import Omni, ask_prompt, read_answer

CREMA = ROOT / "out/real/crema-d"
OUT = ROOT / "out/weight-edit"
GAINS = (0.0, 1.0, 2.0, 4.0, 8.0)
TRANSCRIBE = "Write down exactly the words the speaker said, and nothing else."


def word_error_rate(reference, hypothesis):
    ref = re.findall(r"[a-z']+", reference.lower())
    hyp = re.findall(r"[a-z']+", hypothesis.lower())
    table = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        previous, table[0] = table.copy(), i
        for j, h in enumerate(hyp, 1):
            table[j] = min(previous[j] + 1, table[j - 1] + 1, previous[j - 1] + (r != h))
    return table[-1] / max(1, len(ref))


def subspace(kind, train_rows, embeddings, labels, seed=0):
    x = embeddings[train_rows]
    mu = x.mean(axis=0)
    if kind == "random":
        basis = np.random.default_rng(seed).normal(size=(x.shape[1], len(set(labels)) - 1))
    else:
        means = np.stack([x[labels[train_rows] == e].mean(axis=0) for e in sorted(set(labels))])
        basis = (means - means.mean(axis=0)).T
    q, _ = np.linalg.qr(basis)
    q = q[:, : len(set(labels)) - 1]
    return q.astype(np.float32), mu.astype(np.float32)


def edit_projection(proj, original, basis, mu, gain):
    weight, bias = original
    projector = basis @ basis.T
    scale = gain - 1.0
    proj.weight = mx.array(weight + scale * projector @ weight)
    proj.bias = mx.array(bias + scale * projector @ (bias - mu))


def run(args):
    manifest = json.loads((CREMA / "manifest.json").read_text())
    clips = json.loads((CREMA / "qwen3-omni" / "clips.json").read_text())
    assert [c["file"] for c in clips] == [c["file"] for c in manifest]
    embeddings = np.load(CREMA / "qwen3-omni" / "residual.npz")["during"][:, 0].astype(np.float32)
    labels = np.array([c["emotion"] for c in manifest])
    test_voices = set(make_split()["crema-d"])
    train_rows = np.array([c["voice"] not in test_voices for c in manifest])
    rng = random.Random(0)
    test = [i for i, c in enumerate(manifest) if c["voice"] in test_voices]
    by = {}
    for i in test:
        by.setdefault(labels[i], []).append(i)
    test = sorted(x for group in by.values() for x in rng.sample(group, min(args.per_emotion, len(group))))
    emotions = list(dict.fromkeys(labels.tolist()))
    ask = ask_prompt(emotions)
    omni = Omni(taps=False)
    proj = omni.model.thinker.audio_tower.proj2
    original = (np.array(proj.weight.astype(mx.float32)), np.array(proj.bias.astype(mx.float32)))
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    started = time.time()
    for kind in args.kinds:
        basis, mu = subspace(kind, train_rows, embeddings, labels)
        for gain in GAINS:
            if kind == "random" and gain == 1.0:
                continue
            edit_projection(proj, original, basis, mu, gain)
            for index in test:
                clip = manifest[index]
                asked = omni.generate(ask, clip["file"], max_tokens=6)
                heard = omni.generate(TRANSCRIBE, clip["file"], max_tokens=24, system=None)
                reply = omni.generate("", clip["file"], max_tokens=40) if args.replies else ""
                results.append({"kind": kind, "gain": gain, "index": index, "emotion": clip["emotion"], "text": clip["text"],
                                "voice": clip["voice"], "asked": read_answer(asked, emotions), "heard": heard,
                                "wer": word_error_rate(clip["text"], heard), "reply": reply})
            group = [r for r in results if r["kind"] == kind and r["gain"] == gain]
            print(f"{kind} gain {gain}: asked correct {np.mean([r['asked'] == r['emotion'] for r in group]):.3f}, "
                  f"says neutral {np.mean([r['asked'] == 'neutral' for r in group]):.3f}, "
                  f"WER {np.mean([r['wer'] for r in group]):.3f} ({time.time() - started:.0f}s)", flush=True)
            (OUT / "results.json").write_text(json.dumps(results, indent=1))
    edit_projection(proj, original, basis, mu, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-emotion", type=int, default=25)
    parser.add_argument("--kinds", nargs="+", default=["emotion", "random"])
    parser.add_argument("--replies", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
