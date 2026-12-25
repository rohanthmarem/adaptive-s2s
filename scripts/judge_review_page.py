import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/judges/review"
EMOTIONS = ("neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised")


def pick(rows, total, per_dataset_cap):
    chosen, counts = [], {}
    for row in rows:
        if counts.get(row["dataset"], 0) >= per_dataset_cap:
            continue
        counts[row["dataset"]] = counts.get(row["dataset"], 0) + 1
        chosen.append(row)
        if len(chosen) == total:
            break
    return chosen


def item(row):
    judges = row["judges"]
    reference = row["reference"]
    return {"id": row["id"], "dataset": row["dataset"], "text": row.get("text") or "", "audio": f"a/{Path(row['file']).stem}.mp3",
            "score": round(row["disagreement"]["score"], 3),
            "reference": {k: reference.get(k) for k in ("kind", "mixture", "intended", "raters", "sarcasm", "style", "valence", "arousal")},
            "emotion2vec": [round(v, 3) for v in judges["emotion2vec"]["mixture"]],
            "gemini": {"mixture": [round(v, 3) for v in judges["gemini"]["mixture"]], "delivery": judges["gemini"]["delivery"],
                       "sarcasm": judges["gemini"]["sarcasm"], "confidence": judges["gemini"]["confidence"],
                       "valence": judges["gemini"]["valence"], "arousal": judges["gemini"]["arousal"]} if "gemini" in judges else None,
            "dimensional": {k: round(judges["dimensional"][k], 2) for k in ("valence", "arousal", "dominance")}}


def build(args):
    scored = json.loads((ROOT / "out/judges/scored.json").read_text())
    chosen = pick(scored, args.total, args.per_dataset)
    for stale in (OUT / "a").glob("*.mp3") if (OUT / "a").exists() else []:
        stale.unlink()
    (OUT / "a").mkdir(parents=True, exist_ok=True)
    for row in chosen:
        target = OUT / "a" / f"{Path(row['file']).stem}.mp3"
        if not target.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", row["file"], "-ac", "1", "-ar", "24000", "-b:a", "64k", str(target)], check=True)
    data = {"emotions": EMOTIONS, "items": [item(r) for r in chosen]}
    template = (ROOT / "scripts/judge_review_template.html").read_text()
    (OUT / "index.html").write_text(template.replace("__DATA__", json.dumps(data)))
    print(len(chosen), "clips", {d: sum(r["dataset"] == d for r in chosen) for d in {r["dataset"] for r in chosen}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=60)
    parser.add_argument("--per-dataset", type=int, default=16)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
