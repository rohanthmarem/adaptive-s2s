import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "out/ab-rating"
FEELINGS = ["neutral", "happy", "sad", "angry", "scared", "disgusted", "surprised", "other"]
SUCCESS_BAR = {"tone_lora_preferred_share": 0.60, "lower_bound_above": 0.50,
               "rule": "the tone LoRA counts as better if raters prefer it on at least 60% of clips where they pick one, "
                       "and the speaker-clustered 95% interval stays above 50%. Ties and 'neither' are reported, not counted."}


def build(args):
    from omni_lora import split_reply

    base = json.loads((ROOT / "out/adaptive/base/eval.json").read_text())
    tone = json.loads((ROOT / "out/adaptive/tone-lora/eval.json").read_text())
    rng = random.Random(20261117)
    (OUT / "a").mkdir(parents=True, exist_ok=True)
    items, key = [], {}
    for index, (b, t) in enumerate(zip(base, tone)):
        if b["file"] != t["file"]:
            raise ValueError("base and tone LoRA replies are not for the same clips")
        name = f"{index:03d}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", b["file"], "-ac", "1", "-b:a", "48k", str(OUT / "a" / f"{name}.mp3")], check=True)
        tone_first = rng.random() < 0.5
        first, second = (split_reply(t["reply"])[1], split_reply(b["reply"])[1]) if tone_first else (split_reply(b["reply"])[1], split_reply(t["reply"])[1])
        items.append({"id": name, "text": b["text"], "a": first, "b": second})
        key[name] = {"a": "tone-lora" if tone_first else "base", "b": "base" if tone_first else "tone-lora",
                     "emotion": b["emotion"], "dataset": b["dataset"], "voice": b["voice"],
                     "unseen_sentence": b["unseen_sentence"], "unseen_corpus": b["unseen_corpus"]}
    (OUT / "key.json").write_text(json.dumps({"success_bar": SUCCESS_BAR, "items": key}, indent=1))
    page = (ROOT / "scripts/ab_rating.html").read_text().replace("__ITEMS__", json.dumps(items)).replace("__FEELINGS__", json.dumps(FEELINGS))
    (OUT / "which-reply-fits.html").write_text(page)
    print(OUT / "which-reply-fits.html", len(items), "items")


def score(args):
    key = json.loads((OUT / "key.json").read_text())
    raters = [json.loads(p.read_text()) for p in sorted(args.ratings.glob("*.json"))]
    picks, groups, ties, heard = [], [], 0, []
    for rater in raters:
        data = rater.get("data", rater)
        for item, answer in (data.get("answers") or {}).items():
            meta = key["items"].get(item)
            if not meta:
                continue
            choice = answer.get("choice")
            if choice in ("a", "b"):
                picks.append(meta[choice] == "tone-lora")
                groups.append(meta["voice"])
            elif choice:
                ties += 1
            if answer.get("feeling"):
                heard.append(answer["feeling"] == {"fearful": "scared", "anxious": "scared"}.get(meta["emotion"], meta["emotion"]))
    if not picks:
        print("no ratings yet")
        return
    picks, groups = np.array(picks, float), np.array(groups)
    rng = np.random.default_rng(0)
    keys = np.unique(groups)
    sums = np.array([picks[groups == k].sum() for k in keys])
    sizes = np.array([(groups == k).sum() for k in keys])
    draws = rng.integers(0, len(keys), (4000, len(keys)))
    boots = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.percentile(boots, [2.5, 97.5])
    report = {"raters": len(raters), "judgements_with_a_pick": int(len(picks)), "ties_or_neither": ties,
              "tone_lora_preferred": float(picks.mean()), "interval_95": [float(low), float(high)],
              "meets_success_bar": bool(picks.mean() >= SUCCESS_BAR["tone_lora_preferred_share"] and low > SUCCESS_BAR["lower_bound_above"]),
              "success_bar": SUCCESS_BAR["rule"],
              "raters_named_the_performed_emotion": float(np.mean(heard)) if heard else None}
    (OUT / "score.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    sub.add_parser("build").set_defaults(func=build)
    s = sub.add_parser("score")
    s.add_argument("--ratings", type=Path, default=OUT / "ratings")
    s.set_defaults(func=score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
