import argparse
import csv
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import soundfile as sf

AUDIO = (
    (
        "https://huggingface.co/datasets/myleslinder/crema-d/resolve/"
        "8a11ae8cb89df0d49a85ab0a64410a9f354c11e4/data/crema_d.tar.gz"
    ),
    "87b9dcce1fdcad68f8769201e047b505ff31cb38c782a6757aa2fb59c31e5590",
)
VOTES = (
    (
        "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/"
        "1658cd342dff90010aa843eaeebd53610a08b1dc/processedResults/tabulatedVotes.csv"
    ),
    "774d9d759cb5caf2542758a39eca8c0f1d2777f9987ff5d5adf8066d192f377b",
)
EMOTIONS = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
VOICE_ONLY = 1
ORIGINAL_NAMES = {"1040_ITH_SAD_X": "1040_ITH_SAD_XX"}


def fetch(directory, url, digest):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / Path(url).name
    download = path.with_suffix(".part")
    source = path if path.exists() else download
    if source == download:
        with urllib.request.urlopen(url, timeout=120) as response, download.open("wb") as out:
            shutil.copyfileobj(response, out)
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {source}")
    if source == download:
        source.replace(path)
    return path


def voice_votes(rows):
    result = {}
    for row in rows:
        query_type = int(row[""]) // 100_000
        if query_type != VOICE_ONLY:
            continue
        name = row["fileName"]
        counts = [int(row[emotion[0]]) for emotion in EMOTIONS]
        if name in result or min(counts) < 0 or not sum(counts) or sum(counts) != int(row["numResponses"]):
            raise ValueError(f"Invalid voice votes for {name}")
        result[name] = counts
    return result


def prepare(archive, votes, out):
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    with tarfile.open(archive, "r|gz") as files:
        for member in files:
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            stem = Path(member.name).stem
            stem = ORIGINAL_NAMES.get(stem, stem)
            if stem not in votes or stem in entries:
                raise ValueError(f"Unmatched or duplicate audio {stem}")
            speaker, sentence, acted, _ = stem.split("_")
            data = files.extractfile(member).read()
            info = sf.info(io.BytesIO(data))
            if info.channels != 1 or info.samplerate != 16_000 or info.frames < 1:
                raise ValueError(f"Expected mono 16 kHz audio for {stem}")
            target = audio_dir / f"{stem}.wav"
            target.write_bytes(data)
            entries[stem] = {
                "path": str(target),
                "speaker": speaker,
                "sentence": sentence,
                "votes": votes[stem],
                "acted": acted,
            }
    if missing := votes.keys() - entries.keys():
        raise ValueError(f"Missing audio for {len(missing)} clips, including {min(missing)}")
    manifest = out / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(entries[k]) + "\n" for k in sorted(entries)))
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/delivery"))
    args = parser.parse_args()
    sources = args.out / "source"
    with fetch(sources, *VOTES).open(newline="") as f:
        votes = voice_votes(csv.DictReader(f))
    manifest = prepare(fetch(sources, *AUDIO), votes, args.out)
    print(f"{len(votes)} CREMA-D clips, {sum(map(sum, votes.values()))} voice-only votes in {manifest}")


if __name__ == "__main__":
    main()
