from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

CACHE = Path.home() / "Library/Caches/adaptive-s2s/live-asr"
API = CACHE / "api"
MODEL = CACHE / "medium-streaming-en" / "quantized_26_11_02"
BASE = "https://download.moonshine.ai/model/medium-streaming-en/quantized_26_11_02/"
ROOT = Path("experiments/decode/live_asr")
PINS = ROOT / "assets.json"
ARCH = 5
WHEELS = (
    (
        (
            "https://files.pythonhosted.org/packages/25/ad/91ef5908f592faff47dd4e03073b3eb073ce88f984f6bc86031e02057a69/"
            "moonshine_voice-0.1.6-py3-none-macosx_15_0_arm64.whl"
        ),
        18670056,
        "71f0fa9d0b01fa317f86a85e846e9faa247be985f92b50970817dd999e400ff4",
    ),
    (
        (
            "https://files.pythonhosted.org/packages/4b/4c/7a7c3e96f2e72382ff2e60cdaafc0c3644079b388141e7c45228a625f30f/"
            "google_crc32c-1.9.1-cp312-cp312-macosx_12_0_arm64.whl"
        ),
        32809,
        "cbd73c88f95df2c78e8ed9189c70c32d9fd4660906268767ebd0937a0e4dfc6b",
    ),
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "--silent",
                "--show-error",
                "--fail",
                "--proto",
                "=https",
                "--connect-timeout",
                "6",
                "--max-time",
                "180",
                "--speed-time",
                "12",
                "--speed-limit",
                "1024",
                "--max-filesize",
                str(size),
                "--continue-at",
                "-",
                "--output",
                str(partial),
                url,
            ],
            check=True,
            stdin=subprocess.DEVNULL,
        )
        if partial.stat().st_size != size:
            raise ValueError("Truncated download")
        partial.replace(path)
    if path.stat().st_size != size:
        raise ValueError("Unexpected cached file length")


def runtime():
    files = {}
    for url, size, checksum in WHEELS:
        path = CACHE / url.rsplit("/", 1)[1]
        download(url, path, size)
        if digest(path) != checksum:
            raise ValueError("Changed binary package")
        with ZipFile(path) as wheel:
            for item in wheel.infolist():
                name = item.filename
                if not name.startswith(("moonshine_voice/", "google_crc32c/")):
                    continue
                if not name.endswith((".py", ".dylib", ".so")):
                    continue
                with wheel.open(item) as member:
                    expected = hashlib.file_digest(member, "sha256").hexdigest()
                if not (API / name).is_file():
                    wheel.extract(item, API)
                if digest(API / name) != expected:
                    raise ValueError("Unexpected runtime contents")
                files[name] = expected
    return files


def obtain():
    files = runtime()
    sys.path.insert(0, str(API))
    import google_crc32c
    from moonshine_voice.download import _stt_dependency_manifest

    manifest = _stt_dependency_manifest("en", ARCH, include_word_timestamps=True)
    (group,) = manifest["groups"]
    size = sum(f["size"] for f in group["files"])
    total = size + sum(w[1] for w in WHEELS)
    if group["base_url"] + "/" != BASE or total > 500_000_000:
        raise ValueError("Unknown Moonshine release or oversized download")
    hashes = {}
    for f in group["files"]:
        name = f["name"]
        if Path(name).name != name or f["url"] != BASE + name or f["checksum_type"] != "crc32c":
            raise ValueError("Unexpected Moonshine asset")
        path = MODEL / name
        download(f["url"], path, f["size"])
        crc = google_crc32c.Checksum()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                crc.update(chunk)
        if base64.b64encode(crc.digest()).decode() != f["checksum"]:
            raise ValueError("Incorrect official model checksum")
        hashes[name] = digest(path)
        print(name, f["size"], flush=True)
    return {
        "base": BASE,
        "arch": ARCH,
        "model_bytes": size,
        "total_bytes": total,
        "model": hashes,
        "api": files,
    }


def verify():
    spec = json.loads(PINS.read_bytes())
    if spec["arch"] != ARCH or spec["base"] != BASE:
        raise ValueError("Wrong architecture")
    for root, entries in ((API, spec["api"]), (MODEL, spec["model"])):
        if any(digest(root / path) != checksum for path, checksum in entries.items()):
            raise ValueError("Changed asset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "verify"])
    if parser.parse_args().action == "fetch":
        data = obtain()
        if PINS.exists() and json.loads(PINS.read_bytes()) != data:
            raise ValueError("Different release")
        if not PINS.exists():
            ROOT.mkdir(exist_ok=True, parents=True)
            PINS.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    verify()
    print("verified", digest(PINS))
