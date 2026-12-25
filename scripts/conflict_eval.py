import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

SPEC = ROOT / "scripts/conflict_set.yaml"
WORD_EMOTION = {"positive": "happy", "negative": "sad"}


def manifest(root):
    spec = yaml.safe_load(SPEC.read_text())
    rows = []
    for voice, info in spec["voices"].items():
        for emotion in spec["emotions"]:
            for index, text in enumerate(spec["sentences"]):
                path = root / "takes" / f"{voice}_{emotion}_s{index}_k0.wav"
                if path.exists():
                    rows.append({"voice": voice, "sex": info["sex"], "emotion": emotion, "sentence": index, "text": text,
                                 "valence": spec["valence"][index], "file": str(path)})
    (root / "manifest.json").write_text(json.dumps(rows, indent=1))
    return rows, list(spec["emotions"])


def run(args):
    from omni_forced_choice import variants
    from omni_tone import Omni, ask_prompt, read_answer

    rows, emotions = manifest(args.root)
    omni = Omni(taps=True)
    ask = ask_prompt(emotions)
    groups = [variants(omni.tokenizer, e) for e in emotions]
    flat = [t for g in groups for t in g]
    states = []
    started = time.time()
    for index, row in enumerate(rows, 1):
        heard = omni.listen(row["file"])
        states.append(np.stack([heard["during"], heard["after"]]).astype(np.float16))
        probs = omni.listen(row["file"], text=ask, token_ids=flat)["chosen_probs"]
        offset, scores = 0, []
        for g in groups:
            scores.append(float(probs[offset:offset + len(g)].sum()))
            offset += len(g)
        row["forced_choice"] = scores
        row["asked"] = read_answer(omni.generate(ask, row["file"], max_tokens=6), emotions)
        row["reply"] = omni.generate("", row["file"], max_tokens=60)
        if index % 16 == 0:
            print(f"{index}/{len(rows)} ({time.time() - started:.0f}s) [{row['valence']} words, {row['emotion']} voice] "
                  f"asked={row['asked']} reply={row['reply'][:80]!r}", flush=True)
    for row in rows:
        question = ("Someone said something out loud and got the reply below. You cannot hear them; judge only from the "
                    "reply. Which emotion was the speaker most likely expressing? Answer with exactly one word from this "
                    f"list: {', '.join(emotions)}.\n\nThey said: \"{row['text']}\"\nReply: {row['reply']}")
        row["judged"] = read_answer(omni.generate(question, max_tokens=6, system=None), emotions)
    out = args.root / "qwen3-omni"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    np.save(out / "states.npy", np.stack(states))
    summarise(args)


def summarise(args):
    rows = json.loads((args.root / "qwen3-omni" / "results.json").read_text())
    emotions = ["neutral", "happy", "sad", "angry"]
    report = {}
    for valence in ("positive", "negative"):
        for emotion in emotions:
            cell = [r for r in rows if r["valence"] == valence and r["emotion"] == emotion]
            if not cell:
                continue
            words = WORD_EMOTION[valence]
            forced = [emotions[int(np.argmax(r["forced_choice"]))] for r in cell]
            report[f"{valence} words, {emotion} voice"] = {
                "n": len(cell), "conflict": emotion not in ("neutral", words),
                "asked_says_voice": float(np.mean([r["asked"] == emotion for r in cell])),
                "asked_says_words": float(np.mean([r["asked"] == words for r in cell])),
                "forced_choice_says_voice": float(np.mean([f == emotion for f in forced])),
                "reply_follows_voice": float(np.mean([r["judged"] == emotion for r in cell])),
                "reply_follows_words": float(np.mean([r["judged"] == words for r in cell])),
            }
    conflict = [r for r in rows if r["emotion"] not in ("neutral", WORD_EMOTION[r["valence"]])]
    report["all conflict clips"] = {
        "n": len(conflict),
        "asked_says_voice": float(np.mean([r["asked"] == r["emotion"] for r in conflict])),
        "asked_says_words": float(np.mean([r["asked"] == WORD_EMOTION[r["valence"]] for r in conflict])),
        "reply_follows_voice": float(np.mean([r["judged"] == r["emotion"] for r in conflict])),
        "reply_follows_words": float(np.mean([r["judged"] == WORD_EMOTION[r["valence"]] for r in conflict])),
    }
    states = np.load(args.root / "qwen3-omni" / "states.npy").astype(np.float64)
    from probe_compare import logistic_accuracy

    labels = np.array([r["emotion"] for r in rows])
    groups = np.array([r["voice"] for r in rows])
    report["voice_emotion_probe"] = {f"layer {layer - 1}": {site: float(logistic_accuracy(states[:, s, layer], labels, groups).mean())
                                                            for s, site in enumerate(("during", "after"))}
                                     for layer in (8, 24, 48)}
    (args.root / "qwen3-omni" / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "summarise"])
    parser.add_argument("--root", type=Path, default=ROOT / "out/conflict")
    args = parser.parse_args()
    run(args) if args.mode == "run" else summarise(args)


if __name__ == "__main__":
    main()
