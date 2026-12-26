import argparse
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

BASE = Path("data/conversation")
LABELS = Path("experiments/ranking/astra_ami_sbc_rankings.json")
MIRROR = "ggfox00000/dia-AMICorpus-all"
REVISION = "a249db53de253a3a0a864c93a51d613159dfec7c"


def identities(row):
    speakers = row["speakers"]
    values = speakers.values() if isinstance(speakers, dict) else speakers
    return {(row["source"] == "sbc", s) for s in values if s}


def partition(rows, pairs):
    held = {p["meeting"] for p in pairs if p["split"] != "train"}
    held.update(r["meeting"] for r in rows if r["split"] != "train")
    blocked = {(False, p["speaker"]) for p in pairs if p["corpus"] == "ami" and p["split"] != "train"}
    for row in rows:
        if row["meeting"] in held:
            blocked.update(identities(row))
    selected = []
    excluded = {}
    for row in rows:
        if row["meeting"] in held:
            excluded[row["meeting"]] = "meeting"
        elif blocked.intersection(identities(row)):
            excluded[row["meeting"]] = "speaker"
        else:
            selected.append(row)
    return selected, excluded


def inventory():
    rows = []
    for folder in ("", "sbc", "ami_scenario"):
        source = folder or "ami"
        records = json.loads((BASE / folder / "manifest.json").read_text())
        rows.extend(r | {"source": source, "folder": str(BASE / folder)} for r in records)
    return partition(rows, json.loads(LABELS.read_text())["pairs"])


def file_for(row):
    folder = Path(row["folder"])
    suffix = ".wav" if row["source"] == "sbc" else ".Mix-Headset.wav"
    return folder / ("audio_samples" if row["source"] == "ami_scenario" else "audio") / (row["meeting"] + suffix)


def ensure_audio(row):
    path = file_for(row)
    if not path.is_file() and row["source"] == "ami_scenario":
        url = f"https://huggingface.co/datasets/{MIRROR}/resolve/{REVISION}/amicorpus/{row['meeting']}/audio/{path.name}"
        temp = path.with_suffix(".tmp")
        subprocess.run(["curl", "-fsSL", "--connect-timeout", "10", "--max-time", "180", "--retry", "3",
                        url, "-o", str(temp)], check=True)
        if sf.info(temp).frames != row["samples"]:
            raise ValueError(f"Wrong length for {path}")
        temp.replace(path)
    meta = sf.info(path)
    if abs(meta.frames - row["samples"]) > 1 or meta.samplerate != 16000:
        raise ValueError(f"Wrong duration or rate for {path}")
    return path


def stats(rows, excluded):
    hours = defaultdict(float)
    for row in rows:
        hours[row["source"]] += row["samples"] / 57600000
    return {
        "training_hours": dict(hours),
        "included": dict(Counter(r["source"] for r in rows)),
        "excluded": excluded,
        "train": sorted(r["meeting"] for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("out/encoder_v6/conversations.json"))
    args = parser.parse_args()
    rows, excluded = inventory()
    report = stats(rows, excluded)
    print(report["training_hours"], report["included"], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.fetch:
        for index, row in enumerate(rows):
            print(index + 1, len(rows), ensure_audio(row), flush=True)
