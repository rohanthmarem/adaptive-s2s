from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import urllib.request
import wave
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "out/maptask"
SOURCE = WORK / "source"
SPEC = ROOT / "experiments/reasoning/maptask_split.json"
PIN = "1c38ecc2005db064b4dddad768e50590ff6c216b0a9cff8e79751c1306432501"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_checked(path, digest):
    if checksum(path) != digest:
        raise ValueError(f"Fingerprint changed for {path.name}")
    return path.read_bytes()


PLAN = json.loads(read_checked(SPEC, PIN))
ARCHIVE = SOURCE / PLAN["annotations"]["url"].rsplit("/", 1)[1]


def save(path, content):
    if path.is_file():
        if path.read_bytes() != content:
            raise ValueError(f"Different data already exists at {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(content)
    tmp.replace(path)


def fetch(url, path, limit, expected=None):
    if not url.startswith("https://groups.inf.ed.ac.uk/maptask/"):
        raise ValueError("Unexpected media host")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        partial = path.with_suffix(path.suffix + ".part")
        size = 0
        digest = hashlib.sha256()
        req = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
        with urllib.request.urlopen(req, timeout=18) as response:
            total = int(response.headers["Content-Length"])
            if response.status != 200 or not 0 < total <= limit:
                raise ValueError("Download outside budget")
            with partial.open("wb") as out:
                while data := response.read(262144):
                    size += len(data)
                    if size > total:
                        raise ValueError("Oversized response")
                    digest.update(data)
                    out.write(data)
        if size != total or expected and digest.hexdigest() != expected:
            raise ValueError("Incomplete or mismatched public file")
        partial.replace(path)
        return digest.hexdigest()
    if path.stat().st_size > limit:
        raise ValueError("Cached file exceeds budget")
    digest = checksum(path)
    if expected and digest != expected:
        raise ValueError("Unexpected cached data")
    return digest


def storage():
    cfg = PLAN["annotations"]
    fetch(cfg["url"], ARCHIVE, cfg["bytes"], cfg["sha256"])
    audio = PLAN["signals"]
    fetch(audio["license_url"], SOURCE / "audio_license.html", 100000, audio["license_sha256"])


def dialogues(part):
    for quad in PLAN["split"][part]["quads"]:
        for speaker_group in ("e", "n"):
            for index in range(1, 9):
                yield f"q{quad}{speaker_group}c{index}"


def audio_path(dialogue):
    if not re.fullmatch(r"q[1-8][en]c[1-8]", dialogue):
        raise ValueError("Unknown dialogue")
    return SOURCE / "dialogues" / (dialogue + ".mix.wav")


def inspect(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (2, 2, 20000, "NONE"):
            raise ValueError("Unexpected dialogue format")
        n = f.getnframes()
        if n <= 0:
            raise ValueError("Empty dialogue")
        f.setpos(n - 1)
        if len(f.readframes(1)) != 4:
            with path.open("rb") as raw:
                header = raw.read(44)
            if header[36:40] != b"data" or struct.unpack_from("<I", header, 40)[0] != 4 * n:
                raise ValueError("Unrecognized truncated source")
            available = (path.stat().st_size - 44) // 4
            if not 0 < available < n:
                raise ValueError("Invalid dialogue length")
            f.setpos(available - 1)
            if len(f.readframes(1)) != 4:
                raise ValueError("Unusable dialogue prefix")
            return available
        return n


def download(part, remaining, limit):
    cfg = PLAN["signals"]
    manifest = SOURCE / (part + ".json")
    pinned = json.loads(manifest.read_bytes()) if manifest.exists() else {}
    rows = {}
    start = monotonic()
    for i, name in enumerate(dialogues(part), 1):
        if limit and i > limit:
            return remaining
        path = audio_path(name)
        digest = fetch(
            cfg["directory"] + path.name,
            path,
            min(remaining, cfg["per_file_maximum"]),
            pinned.get(name, {}).get("sha256"),
        )
        remaining -= path.stat().st_size
        rows[name] = {"bytes": path.stat().st_size, "frames": inspect(path), "sha256": digest}
        print(part, i, name, rows[name]["bytes"], round(monotonic() - start, 2), flush=True)
    save(manifest, (json.dumps(rows, indent=2, sort_keys=True) + "\n").encode())
    print(part, "files", len(rows), "sha", checksum(manifest), flush=True)
    return remaining


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", action="append", choices=tuple(PLAN["split"]))
    p.add_argument("--limit", type=int)
    options = p.parse_args()
    storage()
    remaining = PLAN["signals"]["total_maximum"]
    for part in dict.fromkeys(options.split or PLAN["split"]):
        remaining = download(part, remaining, options.limit)
