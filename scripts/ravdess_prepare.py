import argparse
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "xbgoose/ravdess"
FILES = ("data/train-00000-of-00002-94d632c9f1f51bbe.parquet", "data/train-00001-of-00002-bcaf733d4b46d6b2.parquet")
EMOTIONS = {"neutral": "neutral", "calm": "calm", "happy": "happy", "sad": "sad", "angry": "angry",
            "fearful": "fearful", "disgust": "disgusted", "surprised": "surprised"}
ORDER = list(EMOTIONS.values())
STATEMENTS = ["Kids are talking by the door", "Dogs are sitting by the door"]


def prepare(args):
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    audio_dir = args.out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name in FILES:
        for row in pq.read_table(hf_hub_download(DATASET, name, repo_type="dataset")).to_pylist():
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            audio = audio if audio.ndim == 1 else audio.mean(axis=1)
            emotion = EMOTIONS[row["emotion"]]
            stem = f"a{row['actor']:02d}_{emotion}_{row['emotional_intensity']}_s{STATEMENTS.index(row['statement'])}_r{row['repetition'][0]}"
            target = audio_dir / f"{stem}.wav"
            sf.write(target, audio, rate)
            manifest.append({"voice": f"a{row['actor']:02d}", "sex": row["gender"], "emotion": emotion,
                             "sentence": STATEMENTS.index(row["statement"]), "text": row["statement"] + ".",
                             "intensity": row["emotional_intensity"], "repetition": row["repetition"][0],
                             "file": str(target), "seconds": round(len(audio) / rate, 2)})
    manifest.sort(key=lambda c: (c["voice"], c["sentence"], ORDER.index(c["emotion"]), c["intensity"], c["repetition"]))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(len(manifest), "clips from", len({c["voice"] for c in manifest}), "actors")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "out/real/ravdess")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
