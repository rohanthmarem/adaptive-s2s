import argparse
import hashlib
import io
import json
import re
import tarfile
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from scripts.v6_cache import cached, digest, save
from scripts.v6_rav_ratings_data import committed

ROOT = Path("out/encoder_v6/subesco")
PLAN = Path("experiments/encoder_v6/exits_plan.json")
INPUTS = PLAN.with_name("subesco_inputs.json")
ARCHIVE_LOCK = PLAN.with_name("subesco_predictions.json")
SPEC = json.loads(PLAN.read_bytes())["subesco"]
ARCHIVE = ROOT / SPEC["archive"]
INDEX = ROOT / "inventory.json"
BATCH = 100
PATTERN = re.compile(r"([FM])_([0-9]{1,2})_([A-Z]+)_S_([0-9]{1,2})_([A-Z]+)_(?:TAKE_)?([0-9])\.WAV")


class Clip(NamedTuple):
    actor: str
    number: int
    sentence: int
    emotion: int
    repetition: int

    @property
    def key(self):
        return self.actor, self.sentence, self.emotion, self.repetition


def canonical_emotion(label):
    forms = {"angry": "anger", "happy": "happiness", "sad": "sadness"}
    return forms.get(label.lower(), label.lower())


def parse(name):
    filename = name.upper()
    if filename == "F_02_MONIKA_S_2_SURPRISE_3].WAV":
        filename = filename.replace("]", "")
    match = PATTERN.fullmatch(filename)
    if not match:
        raise ValueError(f"Unknown SUBESCO filename {name!r}")
    sex, number, actor, sentence, emotion, repetition = match.groups()
    value = Clip(
        f"{sex}_{actor}",
        int(number),
        int(sentence),
        SPEC["emotions"].index(canonical_emotion(emotion)),
        int(repetition),
    )
    if not (
        1 <= value.number <= SPEC["speakers"]
        and 1 <= value.sentence <= SPEC["sentences"]
        and 1 <= value.repetition <= SPEC["repeats"]
    ):
        raise ValueError("Recording index outside the SUBESCO design")
    return value


def verify_grid(names):
    rows = [parse(name) for name in names]
    people = {row.actor: row.number for row in rows}
    if (
        len(rows) != SPEC["size"]
        or len({row.key for row in rows}) != len(rows)
        or any(people[x.actor] != x.number for x in rows)
        or len({(actor[0], n) for actor, n in people.items()}) != len(people)
        or Counter(k[0] for k in people) != {"F": 10, "M": 10}
        or set(Counter(row.actor for row in rows).values()) != {350}
    ):
        raise ValueError("Incomplete or duplicated SUBESCO design")
    return {
        "size": len(rows),
        "actors": len(people),
        "sentences": SPEC["sentences"],
        "repeats": SPEC["repeats"],
        "each_emotion": len(rows) // len(SPEC["emotions"]),
    }


def verify_archive(path, length, expected):
    if path.stat().st_size != length or digest(path) != expected:
        raise ValueError("SUBESCO archive length or digest mismatch")


def pull():
    import requests

    ROOT.mkdir(parents=True, exist_ok=True)
    length = SPEC["bytes"]
    if ARCHIVE.exists():
        verify_archive(ARCHIVE, length, SPEC["sha"])
        return
    part = ARCHIVE.with_suffix(".part")
    url = f"{SPEC['source']}/resolve/{SPEC['revision']}/{SPEC['archive']}"
    offset = part.stat().st_size if part.exists() else 0
    if offset < length:
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with requests.get(url, headers=headers, stream=True, timeout=(7, 18)) as response:
            response.raise_for_status()
            if response.status_code == 206:
                if response.headers.get("Content-Range") != f"bytes {offset}-{length - 1}/{length}":
                    raise ValueError("Wrong archive range")
            elif response.status_code == 200:
                offset = 0
            else:
                raise ValueError("Unexpected archive response")
            with part.open("ab" if offset else "wb") as out:
                if out.tell() != offset:
                    raise ValueError("Partial archive changed")
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if out.tell() + len(chunk) > length:
                        raise ValueError("Oversized archive")
                    out.write(chunk)
                    if out.tell() // (128 << 20) > offset // (128 << 20):
                        offset = out.tell()
                        print(offset, length, flush=True)
    verify_archive(part, length, SPEC["sha"])
    part.replace(ARCHIVE)
    print("verified", length, SPEC["sha"])


def members(path):
    with tarfile.open(path, mode="r|gz") as stream:
        for info in stream:
            name = PurePosixPath(info.name)
            if name.is_absolute() or ".." in name.parts or not (info.isdir() or info.isreg()):
                raise ValueError("Unexpected archive member")
            if info.isdir() or name.suffix.lower() != ".wav" or name.name.startswith("._"):
                continue
            if not 0 < info.size <= 4 * 1024 * 1024:
                raise ValueError("Unexpected size for an individual utterance")
            parse(name.name)
            with stream.extractfile(info) as f:
                value = f.read(info.size)
            if len(value) != info.size:
                raise ValueError("Truncated archive member")
            yield name.name, value


def features(value):
    import soundfile as sf

    from adaptive_s2s.causal_prosody import extract_causal_frames
    from scripts.v6_language_features import normalize

    signal, rate = sf.read(io.BytesIO(value), dtype="float32")
    if signal.ndim == 2 and signal.shape[1] == 2:
        signal = signal.mean(axis=1)
    x = normalize(signal, rate)
    usable = len(x) // 1280 * 1280
    if usable < 1280 or len(x) > 30 * 16000:
        raise ValueError("Unexpected recording duration")
    return extract_causal_frames(x[:usable])[0]


def code():
    return {
        p: digest(Path(p))
        for p in [
            "scripts/v6_subesco.py",
            "scripts/v6_cache.py",
            "scripts/v6_language_features.py",
            "src/adaptive_s2s/causal_prosody.py",
        ]
    }


def store_batch(path, samples, dependencies):
    import numpy as np

    order = hashlib.sha256()
    for name, value in samples:
        order.update(json.dumps(name).encode("utf8"))
        order.update(hashlib.sha256(value).digest())
    key = {"source": order.hexdigest(), "code": dependencies}
    if not cached(path, key):
        series = [features(raw) for _, raw in samples]
        ticks = np.asarray([len(x) // 4 for x in series], dtype=np.int32)
        frames = np.concatenate(series)
        if (
            frames.shape != (int(ticks.sum()) * 4, 42)
            or frames.dtype != np.float32
            or ticks.min() < 1
        ):
            raise ValueError("Incomplete causal features")
        save(path, key, {"ticks": ticks, "frames": frames})
    with np.load(path) as payload:
        total = int(payload["ticks"].sum())
    return {
        "file": path.name,
        "n": len(samples),
        "ticks": total,
        "sha": digest(path),
        "source": key["source"],
    }


def extract(seconds):
    from scripts.v6_nv_hold import write_once

    deadline = time.monotonic() + seconds
    verify_archive(ARCHIVE, SPEC["bytes"], SPEC["sha"])
    dependencies = code()
    inventory = []
    hashes = set()
    batch = []
    blocks = []
    for name, value in members(ARCHIVE):
        inventory.append(name)
        hashes.add(hashlib.sha256(value).digest())
        batch.append((name, value))
        if len(inventory) > SPEC["size"]:
            raise ValueError("Too many utterances")
        if len(batch) == BATCH:
            dest = ROOT / f"bank_{len(blocks):03}.npz"
            blocks.append(store_batch(dest, batch, dependencies))
            print(len(inventory), blocks[-1]["ticks"], flush=True)
            batch = []
            if time.monotonic() >= deadline and len(inventory) < SPEC["size"]:
                return
    grid = verify_grid(inventory)
    if batch:
        raise ValueError("Partial SUBESCO block")
    write_once(INDEX, inventory)
    record = {
        "archive": SPEC["sha"],
        "plan": digest(PLAN),
        "inventory": digest(INDEX),
        "grid": grid,
        "distinct_wav_bytes": len(hashes),
        "stereo": "mean_channels_before_resampling",
        "ticks": sum(bl["ticks"] for bl in blocks),
        "blocks": blocks,
        "code": dependencies,
    }
    write_once(INPUTS, record)
    print(grid, record["ticks"], len(hashes))


def manifest():
    receipt = committed(INPUTS)
    names = json.loads(INDEX.read_bytes())
    if (
        receipt["code"] != code()
        or receipt["plan"] != digest(PLAN)
        or receipt["inventory"] != digest(INDEX)
        or receipt["archive"] != SPEC["sha"]
        or receipt["grid"] != verify_grid(names)
        or len(receipt["blocks"]) * BATCH != len(names)
        or receipt["ticks"] != sum(b["ticks"] for b in receipt["blocks"])
        or any(
            b["n"] != BATCH or b["file"] != f"bank_{i:03}.npz"
            for i, b in enumerate(receipt["blocks"])
        )
    ):
        raise ValueError("SUBESCO input inventory or code changed")
    return names, receipt["blocks"]


def banks(blocks):
    import numpy as np

    for block in blocks:
        path = ROOT / block["file"]
        if digest(path) != block["sha"]:
            raise ValueError("Changed input block")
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
            raise ValueError("Inconsistent feature block")
        yield raw


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["pull", "extract"])
    cli.add_argument("--seconds", type=float, default=86400)
    args = cli.parse_args()
    if committed(PLAN)["subesco"] != SPEC:
        raise ValueError("Changed SUBESCO protocol")
    if args.action == "pull":
        pull()
    else:
        extract(args.seconds)
