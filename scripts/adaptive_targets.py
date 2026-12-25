import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

FEELINGS = {
    "neutral": "calm and matter-of-fact, with no particular emotion",
    "calm": "calm and relaxed",
    "happy": "happy and excited",
    "sad": "sad and low, close to tears",
    "angry": "angry and frustrated",
    "fearful": "scared and anxious",
    "anxious": "anxious and nervous",
    "disgusted": "disgusted and grossed out",
    "surprised": "genuinely surprised, as if they can't believe it",
    "bored": "bored and uninterested",
    "sarcastic": "sarcastic, meaning the opposite of what the words say",
    "amused": "amused, trying not to laugh",
    "tender": "tender and affectionate",
    "contemptuous": "contemptuous and dismissive",
}
VARIANTS = 3
DATASETS = {"crema-d": ROOT / "out/real/crema-d/manifest.json", "ravdess": ROOT / "out/real/ravdess/manifest.json",
            "synthetic": ROOT / "out/emotions/manifest.json"}


def instruction(text, emotion, variant):
    styles = ["Respond the way a perceptive close friend would.",
              "Respond the way a warm, emotionally intelligent person would on a phone call.",
              "Respond naturally and briefly, the way a caring friend would in real life."]
    return (f'Someone says to you out loud: "{text}"\n'
            f"From their voice it is obvious that they are {FEELINGS[emotion]}. "
            f"{styles[variant % len(styles)]} Your reply must fit both what they said and how they said it. "
            "Do not quote their emotion back with a stock phrase like 'you sound ...'; react to it the way a person would. "
            "Keep it to one or two short spoken sentences.\n"
            "Then on a new line write DELIVERY: followed by 3 to 6 words describing how your reply should be spoken "
            "(tone, pace, energy).\nFormat:\nREPLY: <reply>\nDELIVERY: <words>")


def parse(raw):
    reply = re.search(r"REPLY:\s*(.+?)(?:\n|$)", raw)
    delivery = re.search(r"DELIVERY:\s*(.+?)(?:\n|$)", raw)
    if not reply:
        return None
    return {"reply": reply.group(1).strip().strip('"'), "delivery": delivery.group(1).strip() if delivery else ""}


def pairs():
    seen = {}
    for name, path in DATASETS.items():
        if not path.exists():
            continue
        for clip in json.loads(path.read_text()):
            seen[f"{name}|{clip['text']}|{clip['emotion']}"] = (clip["text"], clip["emotion"])
    return seen


def run(args):
    from omni_tone import Omni

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    targets = json.loads(out.read_text()) if out.exists() else {}
    import mlx.core as mx

    mx.random.seed(0)
    omni = Omni(taps=False)
    todo = pairs()
    started = time.time()
    for index, (key, (text, emotion)) in enumerate(todo.items(), 1):
        if len(targets.get(key, [])) >= VARIANTS:
            continue
        found = []
        for variant in range(VARIANTS * 2):
            parsed = parse(omni.generate(instruction(text, emotion, variant), max_tokens=90, system=None, temperature=0.8))
            if parsed and parsed["reply"] and parsed["reply"] not in [f["reply"] for f in found]:
                found.append(parsed)
            if len(found) >= VARIANTS:
                break
        targets[key] = found
        if index % 20 == 0:
            out.write_text(json.dumps(targets, indent=1))
            print(f"{index}/{len(todo)} pairs in {time.time() - started:.0f}s: {key} -> {found[0] if found else None}", flush=True)
    out.write_text(json.dumps(targets, indent=1))
    print(f"wrote {len(targets)} pairs to {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "out/adaptive/targets.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
