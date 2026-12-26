import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
from itertools import batched
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
import soxr
from e2v_features import digest
from v6_ssl_cache import WIDTH

from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.delivery_model import RATE

OUT = Path("out/encoder_v6/naturalvoices")
REPO = "JHU-SmileLab/NaturalVoices_VC_0.1"
FILENAME = "NaturalVoices_VC_10%.tar.gz"
REVISION = "afc75eeff6c40e5b227c1244988f61788d90afa5"
CHECKSUM = "270540db034d5dc71f5fb35cb06cbdd75af52824315dc86d6a323b30f5c9e3e8"
LICENSES = "https://raw.githubusercontent.com/Lab-MSP/NaturalVoices/main/audio_license.csv"
LICENSE_SHA = "04959da77b3cb4cf62985fe44f41da391509b84d821a4d7eeac5280a24bf0dd5"
ALLOWED = {"cc-by", "cc-by-sa", "public domain"}
CLIP = re.compile(r"(?:\./)?Scaling_10/(MSP-PODCAST_\d+)/(\1_\d+)\.flac")


def download(out):
    from huggingface_hub import hf_hub_download

    hf_hub_download(REPO, FILENAME, repo_type="dataset", revision=REVISION, local_dir=out, etag_timeout=8)
    with urlopen(LICENSES, timeout=10) as response:
        body = response.read()
    if hashlib.sha256(body).hexdigest() != LICENSE_SHA:
        raise ValueError("Unexpected NaturalVoices license manifest")
    (out / "audio_license.csv").write_bytes(body)


def windows(path, licenses, counts):
    seen = set()

    def add(key, amount=1):
        counts[key] = counts.get(key, 0) + amount

    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            if member.name.removeprefix("./").startswith("Test/"):
                add("excluded_test")
                continue
            parsed = CLIP.fullmatch(member.name)
            if not parsed or member.size > 16_000_000:
                raise ValueError("Unexpected NaturalVoices clip")
            show, clip = parsed.groups()
            license_code = licenses.get(show)
            if license_code not in ALLOWED:
                add("excluded_license")
                continue
            with archive.extractfile(member) as handle:
                data = io.BytesIO(handle.read())
            with sf.SoundFile(data) as f:
                if f.channels != 1 or f.samplerate not in (RATE, 44100) or len(f) > f.samplerate * 300:
                    raise ValueError(f"Unexpected audio format for {clip}")
                wave = f.read(dtype="float32")
                add(f"rate_{f.samplerate}")
                if f.samplerate != RATE:
                    wave = soxr.resample(wave, f.samplerate, RATE)
            add("utterances")
            add("samples", len(wave))
            if len(wave) < WIDTH:
                add("short")
                continue
            for start in range((len(wave) % WIDTH) // 2, len(wave) - WIDTH + 1, WIDTH):
                x = wave[start:start + WIDTH]
                key = hashlib.sha256(x).hexdigest()
                if key in seen:
                    add("duplicate_windows")
                    continue
                if not np.isfinite(x).all() or not x.any():
                    add("empty_windows")
                    continue
                seen.add(key)
                add("windows")
                add(f"windows_{license_code}")
                yield {"clip": clip, "start": start, "license": license_code, "sha256": key}, x


def write_block(out, index, batch):
    prefix = out / f"naturalvoices_{index:04d}"
    audio, features = prefix.with_suffix(".wav"), prefix.with_suffix(".npy")
    wave = np.concatenate([signal for _, signal in batch])
    x = np.concatenate([extract_causal_frames(signal)[0].astype(np.float16) for _, signal in batch])
    if not np.isfinite(x).all():
        raise ValueError("Invalid acoustic features")
    sf.write(audio, wave, RATE, subtype="FLOAT")
    np.save(features, x)
    return {"audio": audio.name, "features": features.name, "audio_sha": digest(audio),
            "feature_sha": digest(features), "windows": [row for row, _ in batch]}


def build(out):
    archive, license_file = out / FILENAME, out / "audio_license.csv"
    if digest(license_file) != LICENSE_SHA or digest(archive) != CHECKSUM:
        raise ValueError("Mismatched NaturalVoices inputs")
    with license_file.open() as f:
        reader = csv.reader(f, skipinitialspace=True)
        next(reader)
        licenses = dict(reader)
    records, counts = [], {}
    for index, batch in enumerate(batched(windows(archive, licenses, counts), 512)):
        records.append(write_block(out, index, batch))
        print(index + 1, counts, flush=True)
    if not records:
        raise ValueError("No usable NaturalVoices data")
    info = {
        "repo": REPO, "revision": REVISION, "archive": CHECKSUM, "license_sha": LICENSE_SHA,
        "labels": False, "counts": counts, "hours": counts["windows"] * WIDTH / RATE / 3600,
    }
    destination = out / "manifest.json"
    tmp = destination.with_suffix(".partial")
    tmp.write_text(json.dumps(info | {"blocks": records}, allow_nan=False))
    tmp.replace(destination)
    print(info, flush=True)


def sources(out):
    info = json.loads((out / "manifest.json").read_text())
    if info["labels"] or info["archive"] != CHECKSUM or info["license_sha"] != LICENSE_SHA or info["revision"] != REVISION:
        raise ValueError("Expected the unlabeled NaturalVoices subset")
    for entry in info["blocks"]:
        wav = out / entry["audio"]
        features = out / entry["features"]
        if digest(wav) != entry["audio_sha"] or digest(features) != entry["feature_sha"]:
            raise ValueError("NaturalVoices block changed")
        if len(entry["windows"]) * WIDTH != sf.info(wav).frames:
            raise ValueError("Bad NaturalVoices block length")
        yield wav, "naturalvoices", features, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.download:
        download(args.out)
    build(args.out)
