import argparse
import csv
import io
import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = "confit/cremad-parquet"
GITHUB = "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/"
EMOTIONS = {"NEU": "neutral", "HAP": "happy", "SAD": "sad", "ANG": "angry", "FEA": "fearful", "DIS": "disgusted"}
VOTE = {"N": "neutral", "H": "happy", "S": "sad", "A": "angry", "F": "fearful", "D": "disgusted"}
SENTENCES = {"IEO": "It's eleven o'clock.", "TIE": "That is exactly what happened.", "IOM": "I'm on my way to the meeting.",
             "IWW": "I wonder what this is about.", "TAI": "The airplane is almost full.",
             "MTI": "Maybe tomorrow it will be cold.", "IWL": "I would like a new alarm clock.",
             "ITH": "I think I have a doctor's appointment.", "DFA": "Don't forget a jacket.",
             "ITS": "I think I've seen this before.", "TSI": "The surface is slick.",
             "WSI": "We'll stop in a couple of minutes."}
ORDER = list(SENTENCES)
VOICE_ONLY_BLOCK = 1


def fetch_csv(name):
    with urllib.request.urlopen(GITHUB + name) as response:
        return list(csv.DictReader(io.StringIO(response.read().decode())))


def parse_name(stem):
    actor, sentence, emotion, level = stem.split("_")
    return {"actor": actor, "sentence_code": sentence, "emotion_code": emotion, "level": level}


def wanted(parts):
    if parts["sentence_code"] == "IEO":
        return parts["level"] == ("XX" if parts["emotion_code"] == "NEU" else "MD")
    return parts["level"] == "XX"


def human_votes(rows):
    votes = {}
    for row in rows:
        if int(row[""]) // 100000 != VOICE_ONLY_BLOCK:
            continue
        counts = {VOTE[k]: int(row[k]) for k in VOTE}
        votes[row["fileName"]] = {"counts": counts, "raters": int(row["numResponses"]),
                                  "agreement": float(row["agreement"]), "vote": VOTE[row["emoVote"].split(":")[0]]}
    return votes


def choose_actors(sexes, per_sex, seed=0):
    rng = np.random.default_rng(seed)
    chosen = []
    for sex in ("Female", "Male"):
        pool = sorted(a for a, s in sexes.items() if s == sex)
        chosen += pool if per_sex == 0 else sorted(rng.choice(pool, size=per_sex, replace=False).tolist())
    return chosen


def prepare(args):
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    sexes = {row["ActorID"]: row["Sex"] for row in fetch_csv("VideoDemographics.csv")}
    votes = human_votes(fetch_csv("processedResults/tabulatedVotes.csv"))
    actors = set(choose_actors(sexes, args.per_sex))
    audio_dir = args.out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for split in ("train", "validation", "test"):
        path = hf_hub_download(DATASET, f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
        table = pq.read_table(path, columns=["file", "audio"]).to_pylist()
        for row in table:
            stem = Path(row["file"]).stem
            parts = parse_name(stem)
            if parts["actor"] not in actors or not wanted(parts) or stem not in votes:
                continue
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            target = audio_dir / f"{stem}.wav"
            sf.write(target, audio if audio.ndim == 1 else audio.mean(axis=1), rate)
            vote = votes[stem]
            manifest.append({"voice": parts["actor"], "sex": sexes[parts["actor"]].lower(),
                             "emotion": EMOTIONS[parts["emotion_code"]], "sentence": ORDER.index(parts["sentence_code"]),
                             "text": SENTENCES[parts["sentence_code"]], "file": str(target), "level": parts["level"],
                             "human_vote": vote["vote"], "human_agreement": vote["agreement"],
                             "human_raters": vote["raters"], "human_counts": vote["counts"],
                             "seconds": round(len(audio) / rate, 2)})
    manifest.sort(key=lambda c: (c["voice"], c["sentence"], list(EMOTIONS.values()).index(c["emotion"])))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    human = np.mean([c["human_vote"] == c["emotion"] for c in manifest])
    print(f"{len(manifest)} clips from {len(actors)} actors; voice-only human majority matches the acted emotion {human:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "out/real/crema-d")
    parser.add_argument("--per-sex", type=int, default=12, help="0 takes every actor")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
