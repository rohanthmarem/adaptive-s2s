import argparse
import hashlib
import io
import json
import math
import re
import stat
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from scripts import v6_subesco as frontend
from scripts.v6_cache import digest
from scripts.v6_rav_ratings_data import committed

PLAN = Path("experiments/encoder_v6/mcae_plan.json")
SPEC = json.loads(PLAN.read_bytes())
PUB = SPEC["published"]
ROOT = Path("out/encoder_v6/mcae")
INDEX = ROOT / "recordings.json"
INPUTS = PLAN.with_name("mcae_inputs.json")
LOCK = PLAN.with_name("mcae_predictions.json")
AUDIT = PLAN.with_name("mcae_labels.json")
RESULT = PLAN.with_name("mcae_test.json")
BATCH = SPEC["batch"]
MAX_MEMBER = 12 * 1024 * 1024


class Clip(NamedTuple):
    actor: int
    sentence: int
    emotion: int

    def name(self):
        code = PUB["codes"].index(PUB["order"][self.emotion]) + 1
        return f"{self.actor}{code}{self.sentence:03}"


def parse(name):
    if not re.fullmatch(r"[1-6][1-7][0-9]{3}", name) or not 1 <= int(name[2:]) <= PUB["sentences"]:
        raise ValueError("Malformed Mandarin recording name")
    label = PUB["order"].index(PUB["codes"][int(name[1]) - 1])
    return Clip(int(name[0]), int(name[2:]), label)


def grid(names, spec=PUB):
    keys = [parse(n) for n in names]
    actors = Counter(k.actor for k in keys)
    counts = Counter(k.emotion for k in keys)
    scripts = {k.sentence for k in keys}
    if (
        len(set(keys)) != len(keys)
        or len(keys) != spec["validated"]
        or len(actors) != len(spec["actors"])
        or len(counts) != len(spec["order"])
        or len(scripts) != spec["sentences"]
    ):
        raise ValueError("Unexpected coverage of released Mandarin recordings")
    return {
        "size": len(keys),
        "actor": [actors[a] for a in sorted(actors)],
        "class": [counts[c] for c in sorted(counts)],
        "sentences": len(scripts),
        "actor_sentence": len({(k.actor, k.sentence) for k in keys}),
    }


def files(ratings):
    suffix = ".csv" if ratings else ".zip"
    return {k: SPEC["files"][k] for k in sorted(SPEC["files"]) if k.endswith(suffix)}


def check_file(path, stamp):
    if path.stat().st_size != stamp["bytes"] or digest(path) != stamp["sha256"]:
        raise ValueError("Changed public Mandarin source")
    return path


def download(path, item):
    import requests

    if path.exists():
        return check_file(path, item)
    length = item["bytes"]
    part = path.with_suffix(path.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset < length:
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with requests.get(item["url"], headers=headers, stream=True, timeout=(7, 20)) as response:
            response.raise_for_status()
            if response.status_code == 206:
                if response.headers.get("Content-Range") != f"bytes {offset}-{length - 1}/{length}":
                    raise ValueError("Incomplete OSF byte range")
            elif response.status_code == 200:
                offset = 0
            else:
                raise ValueError("Unexpected OSF response")
            with part.open("ab" if offset else "wb") as f:
                for data in response.iter_content(131072):
                    if f.tell() + len(data) > length:
                        raise ValueError("Unexpected OSF file size")
                    f.write(data)
    check_file(part, item)
    part.replace(path)
    return path


def pull(ratings=False):
    if committed(PLAN) != SPEC:
        raise ValueError("Plan changed during download")
    if ratings:
        from scripts.v6_mcae_predict import verified

        verified()
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, spec in files(ratings).items():
        download(ROOT / name, spec)
        print(name, spec["bytes"], flush=True)


def members(path, category):
    seen = set()
    with zipfile.ZipFile(path) as archive:
        for entry in sorted(archive.infolist(), key=lambda e: e.filename):
            p = PurePosixPath(entry.filename)
            if (
                p.is_absolute()
                or ".." in p.parts
                or "\\" in entry.filename
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise ValueError("Unsafe archive path")
            if (
                entry.is_dir()
                or p.name == ".DS_Store"
                or ("__MACOSX" in p.parts and p.name.startswith("._"))
            ):
                continue
            if (
                p.suffix.lower() != ".wav"
                or p.stem in seen
                or not 0 < entry.file_size <= MAX_MEMBER
            ):
                raise ValueError("Unexpected or duplicate archive member")
            key = parse(p.stem)
            if PUB["order"][key.emotion] != category:
                raise ValueError("Actor emotion code disagrees with archive")
            seen.add(p.stem)
            value = archive.read(entry)
            if len(value) != entry.file_size:
                raise ValueError("Truncated Mandarin recording")
            yield p.stem, value
    if not seen:
        raise ValueError("Missing audio in Mandarin source")


def inspect_wave(raw):
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(raw)) as wav:
        fmt = (wav.samplerate, wav.channels, wav.subtype)
        if (
            wav.format not in ("WAV", "WAVEX")
            or wav.channels not in (1, 2)
            or not 8000 <= wav.samplerate <= 96000
            or not 0.08 * wav.samplerate <= len(wav) <= SPEC["block_seconds"] * wav.samplerate
        ):
            raise ValueError("Unexpected Mandarin wave header")
        pcm = wav.read(dtype="float64", always_2d=True)
        if pcm.shape != (len(wav), wav.channels) or not np.isfinite(pcm).all():
            raise ValueError("Incomplete or non-finite waveform")
    identity = hashlib.sha256(str((fmt[:2], len(pcm))).encode())
    identity.update(pcm.astype("<f8", copy=False).tobytes())
    return fmt, identity.digest()


def code():
    return frontend.code() | {
        str(path): digest(path) for path in (PLAN, Path("scripts/v6_mcae.py"))
    }


def extract(seconds):
    from scripts.v6_nv_hold import write_once

    if committed(PLAN) != SPEC or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid plan or deadline")
    if LOCK.exists() or INPUTS.exists():
        raise ValueError("Refusing to overwrite a locked Mandarin panel")
    until = time.monotonic() + seconds
    identity = code()
    blocks = []
    wave = set()
    pcm = set()
    names = []
    formats = Counter()
    batch = []

    def store():
        dest = ROOT / f"bank_{len(blocks):03}.npz"
        blocks.append(frontend.store_batch(dest, batch, identity))
        batch.clear()

    for name, stamp in files(False).items():
        path = check_file(ROOT / name, stamp)
        for key, raw in members(path, path.stem):
            fmt, sha = inspect_wave(raw)
            names.append(key)
            formats[str(fmt)] += 1
            wave.add(hashlib.sha256(raw).digest())
            pcm.add(sha)
            batch.append((key, raw))
            if len(names) > PUB["validated"]:
                raise ValueError("Unexpected number of released Mandarin utterances")
            if len(batch) == BATCH:
                store()
                if len(blocks) % 10 == 0:
                    print(len(names), len(blocks), flush=True)
                if time.monotonic() >= until and len(names) < PUB["validated"]:
                    return
    if batch:
        store()
    coverage = grid(names)
    if code() != identity:
        raise ValueError("Changed feature extraction code")
    write_once(INDEX, names)
    record = {
        "grid": coverage,
        "distinct_wav": len(wave),
        "distinct_pcm": len(pcm),
        "formats": dict(formats),
        "inventory": digest(INDEX),
        "code": identity,
        "ticks": sum(b["ticks"] for b in blocks),
        "blocks": blocks,
    }
    write_once(INPUTS, record)
    print(coverage, dict(formats), len(wave), len(pcm), record["ticks"])


def manifest():
    item = committed(INPUTS)
    names = json.loads(INDEX.read_bytes())
    blocks = item["blocks"]
    sizes = [min(BATCH, len(names) - i) for i in range(0, len(names), BATCH)]
    if (
        committed(PLAN) != SPEC
        or item["code"] != code()
        or item["inventory"] != digest(INDEX)
        or item["grid"] != grid(names)
        or [block["n"] for block in blocks] != sizes
        or item["ticks"] != sum(b["ticks"] for b in blocks)
        or any(b["file"] != f"bank_{i:03}.npz" for i, b in enumerate(blocks))
    ):
        raise ValueError("Changed Mandarin source inventory")
    return names, blocks


def bank(block):
    import numpy as np

    path = ROOT / block["file"]
    if digest(path) != block["sha"]:
        raise ValueError("Changed Mandarin feature block")
    with np.load(path, allow_pickle=False) as source:
        raw = dict(source)
    if (
        set(raw) != {"ticks", "frames"}
        or raw["ticks"].shape != (block["n"],)
        or int(raw["ticks"].sum()) != block["ticks"]
        or raw["ticks"].min() < 1
        or raw["frames"].shape != (block["ticks"] * 4, 42)
        or not np.isfinite(raw["frames"]).all()
    ):
        raise ValueError("Incomplete Mandarin feature block")
    return raw


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pull", "extract", "ratings"])
    cli.add_argument("--seconds", type=float, default=240)
    args = cli.parse_args()
    if args.stage == "extract":
        extract(args.seconds)
    else:
        pull(args.stage == "ratings")
