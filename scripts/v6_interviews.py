import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

import soundfile as sf
import soxr

SOURCE = "https://lingtools.uoregon.edu/coraal"
CREDIT = "Kendall, Tyler and Charlie Farrington (2023). The Corpus of Regional African American Language. Version 2023.06. https://doi.org/10.7264/1ad5-6t35"
LICENSE = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
RELEASES = {
    "ATL": ("2020.05", 4), "DCB": ("2018.10.06", 14), "LES": ("2021.07", 3),
    "ROC": ("2020.05", 5), "VLD": ("2021.07", 4),
}
ADDITIONAL = {"PRV": ("2018.10.06", 4), "DCA": ("2018.10.06", 10), "DTA": ("2023.06", 10)}


def parts(expanded):
    for releases in ([RELEASES, ADDITIONAL] if expanded else [RELEASES]):
        for i in range(1, max(n for _, n in releases.values()) + 1):
            for corpus, (version, limit) in releases.items():
                if i <= limit:
                    yield corpus, version, i


def convert(archive, output):
    items = []
    with tarfile.open(archive, "r|gz") as files:
        for member in files:
            name = Path(member.name)
            if not member.isfile() or name.suffix.lower() != ".wav" or name.stem.startswith("."):
                continue
            target = output / f"{name.stem}.flac"
            if not target.is_file():
                with files.extractfile(member) as part, (output / "input.wav").open("wb") as raw:
                    while data := part.read(1024 * 1024):
                        raw.write(data)
                with sf.SoundFile(output / "input.wav") as src, sf.SoundFile(
                    target.with_suffix(".temp.flac"), "w", samplerate=16000, channels=1, subtype="PCM_16"
                ) as dest:
                    resampler = soxr.ResampleStream(src.samplerate, 16000, 1)
                    for block in src.blocks(160000, dtype="float32", always_2d=True):
                        dest.write(resampler.resample_chunk(block.mean(axis=1), last=src.tell() >= len(src)))
                (output / "input.wav").unlink()
                target.with_suffix(".temp.flac").replace(target)
            with target.open("rb") as file:
                sha = hashlib.file_digest(file, "sha256").hexdigest()
            items.append({"path": target.name, "samples": sf.info(target).frames, "sha256": sha})
    if not items:
        raise ValueError(f"No interviews in {archive}")
    return items


def prepare(root, hours, expanded=False):
    root.mkdir(parents=True, exist_ok=True)
    result = {"source": SOURCE, "credit": CREDIT, "license": LICENSE, "archives": []}
    seen = set()
    samples = 0
    manifest = root / ("expanded.json" if expanded else "manifest.json")
    for corpus, version, i in parts(expanded):
        stem = f"{corpus}_audio_part{i:02d}_{version}"
        index = root / f"{stem}.json"
        if not index.exists():
            url = f"{SOURCE}/{corpus.lower()}/{version}/{stem}.tar.gz"
            archive = root / f"{stem}.tar.gz"
            print(url, flush=True)
            subprocess.run(["curl", "-fsSL", "--connect-timeout", "10", "--max-time", "420",
                            "--retry", "2", "-C", "-", "-o", str(archive), url], check=True)
            with archive.open("rb") as file:
                sha = hashlib.file_digest(file, "sha256").hexdigest()
            items = convert(archive, root)
            index.write_text(json.dumps({"url": url, "sha256": sha, "items": items}, indent=2))
            archive.unlink()
        record = json.loads(index.read_text())
        result["archives"].append(record)
        for item in record["items"]:
            if item["sha256"] in seen or not (root / item["path"]).is_file():
                raise ValueError(f"Duplicate or missing interview in {index}")
            with (root / item["path"]).open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Damaged interview in {index}")
            seen.add(item["sha256"])
            samples += item["samples"]
        result["hours"] = samples / 16000 / 3600

        print(stem, len(seen), round(result["hours"], 3), flush=True)
        if result["hours"] >= hours:
            tmp = manifest.with_suffix(".partial.json")
            tmp.write_text(json.dumps(result, indent=2))
            tmp.replace(manifest)
            return
    raise ValueError("Insufficient hours in requested components")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/conversation/coraal"))
    p.add_argument("--hours", type=float, default=48)
    p.add_argument("--expanded", action="store_true")
    args = p.parse_args()
    prepare(args.root, args.hours, args.expanded)
