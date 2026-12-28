from __future__ import annotations

import argparse
import io
import json
import re
import stat
import unicodedata
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import numpy as np

from scripts import run_v6_listener_mix as train
from scripts import v6_listener_mix_data as dev
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC = dev.SPEC["transfer"]
ALB = SPEC["albemo"]
RADIO = SPEC["shemo"]
ROOT = train.ROOT / "evaluation"
INDEX = ROOT / "indices.json"
INPUTS = dev.PLAN.with_name("listener_mix_transfer.json")
PREDICTIONS = dev.PLAN.with_name("listener_mix_predictions.json")
AUDIT = dev.PLAN.with_name("listener_mix_ratings.json")
RESULT = dev.PLAN.with_name("listener_mix_test.json")
LANGUAGES = ("albemo", "shemo")
ORDER = ("albemo", *RADIO["sex_order"])
BATCH = 60
MAX_ARCHIVE = 600_000_000
LIMIT_MEDIA = 16_000_000


class Recording(NamedTuple):
    actor: str
    sentence: int
    emotion: int


def parse(archive, name):
    parts = PurePosixPath(name).parts
    if archive == "albemo":
        if len(parts) < 4 or parts[-4] != "recordings":
            raise ValueError("Unexpected Albanian path")
        actor, emotion, file = parts[-3:]
        pattern = re.fullmatch(r"sentence_([1-6])\.wav", file, re.IGNORECASE)
        if not re.fullmatch(r"sp(?:0[1-9]|10)", actor) or not pattern:
            raise ValueError("Invalid Albanian item")
        word = unicodedata.normalize("NFC", emotion).casefold()
        canonical = {"zemerim": "zemërim", "gezim": "gëzim", "frike": "frikë"}.get(word, word)
        return Recording(actor, int(pattern[1]), ALB["emotion_order"].index(canonical))
    if archive not in RADIO["sex_order"] or not parts:
        raise ValueError("Unknown recording collection")
    code = re.fullmatch(r"([FM][0-9]{2})([AFHNSW])([0-9]{2,})\.(?:wav|WAV)", parts[-1])
    if not code or code[1][0] != archive[0].upper():
        raise ValueError("Unknown Persian recording")
    return Recording(code[1], int(code[3]), RADIO["identifiers"][code[2]])


def check_grid(archive, keys):
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate recording key")
    if archive == "albemo":
        expected = {
            Recording(f"sp{i:02}", s, j)
            for i in range(1, 11)
            for s in range(1, 7)
            for j in range(7)
        }
        if set(keys) != expected:
            raise ValueError("Incomplete Albanian inventory")
    else:
        k = RADIO["sex_order"].index(archive)
        counts = {dev.SPEC["order"].index(emotion): v[k] for emotion, v in RADIO["counts"].items()}
        if (
            len({key.actor for key in keys}) != RADIO["actors"][k]
            or Counter(key.emotion for key in keys) != counts
        ):
            raise ValueError("Persian inventory differs from the published table")


def clips(z, archive):
    names = []
    for item in z.infolist():
        name = item.filename
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or stat.S_ISLNK(item.external_attr >> 16)
            or item.flag_bits & 1
        ):
            raise ValueError("Unexpected archive entry")
        if item.is_dir() or path.suffix.lower() != ".wav":
            continue
        if "__MACOSX" in path.parts and path.name.startswith("._"):
            continue
        if not 44 < item.file_size <= LIMIT_MEDIA:
            raise ValueError("Unsafe media size")
        names.append(name)
    names.sort()
    keys = [parse(archive, name) for name in names]
    check_grid(archive, keys)
    return names


def archive_path(key):
    if key not in ORDER:
        raise ValueError("Unregistered archive")
    return ROOT / f"{key}.zip"


def archive_url(key):
    if key == "albemo":
        return ALB["url"]
    return RADIO["base"] + RADIO["commit"] + "/" + key + ".zip"


def archive_sha(key, path):
    if not path.is_file() or path.stat().st_size > MAX_ARCHIVE or path.stat().st_size < 1:
        raise ValueError("Invalid archive")
    if key == "albemo":
        if digest(path, "md5") != ALB["md5"]:
            raise ValueError("Albanian archive digest mismatch")
        return digest(path)
    sha = digest(path)
    if {"bytes": path.stat().st_size, "sha256": sha} != RADIO["archives"][key]:
        raise ValueError("Persian LFS object mismatch")
    return sha


def pull(key):
    import requests

    path = archive_path(key)
    ROOT.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return archive_sha(key, path)
    partial = path.with_suffix(".partial")
    size = partial.stat().st_size if partial.is_file() else 0
    expected = RADIO["archives"].get(key, {}).get("bytes")
    if size != expected:
        headers = {"Accept-Encoding": "identity"}
        if size:
            headers["Range"] = f"bytes={size}-"
        with requests.get(
            archive_url(key), headers=headers, stream=True, timeout=(8, 20)
        ) as response:
            response.raise_for_status()
            if response.status_code == 206:
                field = response.headers.get("Content-Range", "")
                frame = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", field)
                if (
                    not frame
                    or int(frame[1]) != size
                    or int(frame[2]) + 1 != int(frame[3])
                    or (expected and int(frame[3]) != expected)
                ):
                    raise ValueError("Unexpected archive range")
            elif response.status_code == 200:
                size = 0
            else:
                raise ValueError("Invalid transfer response")
            with partial.open("ab" if size else "wb") as target:
                for chunk in response.iter_content(1 << 20):
                    size += len(chunk)
                    if size > (expected or MAX_ARCHIVE):
                        raise ValueError("Excess archive bytes")
                    target.write(chunk)
    sha = archive_sha(key, partial)
    partial.rename(path)
    return sha


def require_seals():
    dev.validate_plan()
    return {p: train.sources(p) for p in dev.CONFIG["parents"]}


def dependencies():
    paths = [
        dev.PLAN,
        dev.LOCK,
        *(train.lock(p) for p in dev.CONFIG["parents"]),
        Path(__file__),
        Path(dev.__file__),
        Path(train.__file__),
        Path("src/adaptive_s2s/causal_prosody.py"),
        Path("scripts/v6_language_features.py"),
    ]
    return {str(p): digest(p) for p in paths}


def features(archive, value):
    import soundfile as sf

    from adaptive_s2s.causal_prosody import extract_causal_frames
    from scripts.v6_language_features import normalize

    with sf.SoundFile(io.BytesIO(value)) as sound:
        sr = sound.samplerate
        if (
            sound.channels != 1
            or sound.frames > sr * RADIO["window_seconds"]
            or sound.format not in ("WAV", "WAVEX")
        ):
            raise ValueError("Expected one finite short recording")
        if archive == "albemo" and (sr != 48000 or sound.subtype != "PCM_16"):
            raise ValueError("Invalid Albanian PCM format")
        signal = sound.read(dtype="float32")
        if len(signal) != sound.frames:
            raise ValueError("Short recording read")
    pcm = normalize(signal, sr)
    usable = len(pcm) // 1280 * 1280
    if usable < 1280:
        raise ValueError("Missing frame")
    out = extract_causal_frames(pcm[:usable])[0]
    if out.shape != (usable // 320, 42) or not np.isfinite(out).all() or out.dtype != np.float32:
        raise ValueError("Incomplete frame sequence")
    return out


def held_hashes(bank):
    x = np.rint(np.clip(bank["frames"] * train.prior.growth.SCHEMA["scale"], -127, 127)).astype(
        np.int8
    )
    return dev.fingerprints(x, bank["ticks"])


def reject_overlaps(known, new):
    if any(h in known for h in new) or len(set(new)) != len(new):
        raise ValueError("Repeated evaluation features")
    known.update(new)


def bank(block):
    path = ROOT / block["file"]
    if digest(path) != block["sha"]:
        raise ValueError("Changed features")
    with np.load(path, allow_pickle=False) as data:
        raw = dict(data)
    if (
        set(raw) != {"frames", "ticks"}
        or raw["frames"].dtype != np.float32
        or not np.isfinite(raw["frames"]).all()
        or len(raw["ticks"]) != block["n"]
        or int(raw["ticks"].sum()) != block["ticks"]
    ):
        raise ValueError("Invalid held batch")
    dev.check_layout(raw["frames"], raw["ticks"])
    return raw


def slices(index):
    for language, archives in (("albemo", ("albemo",)), ("shemo", tuple(RADIO["sex_order"]))):
        rows = [(a, name) for a in archives for name in index[a]]
        if len(rows) != SPEC[language]["rows"]:
            raise ValueError("Incomplete corpus")
        for offset in range(0, len(rows), BATCH):
            yield language, f"{language}_{offset // BATCH:03}.npz", rows[offset : offset + BATCH]


def training_keys():
    known = set()
    primary = train.prior.growth.examples()[0]
    known.update(dev.fingerprints(primary["frames"], primary["ticks"]))
    for extra in dev.records():
        known.update(dev.fingerprints(extra.frames, extra.ticks))
    return known


def extract():
    require_seals()
    if INPUTS.exists() or PREDICTIONS.exists() or AUDIT.exists() or RESULT.exists():
        raise ValueError("Evaluation already sealed")
    code = dependencies()
    archives = {a: archive_sha(a, archive_path(a)) for a in ORDER}
    existing = training_keys()
    blocks = []
    with ExitStack() as stack:
        zips = {a: stack.enter_context(zipfile.ZipFile(archive_path(a))) for a in ORDER}
        index = {a: clips(zips[a], a) for a in ORDER}
        write_once(INDEX, index)
        for language, file, rows in slices(index):
            path = ROOT / file
            tag = {"code": code, "archives": archives, "index": digest(INDEX), "file": file}
            if not cached(path, tag):
                series = [features(a, zips[a].read(name)) for a, name in rows]
                ticks = np.array([len(x) // 4 for x in series], dtype=np.int32)
                save(path, tag, {"frames": np.concatenate(series), "ticks": ticks})
            with np.load(path, allow_pickle=False) as payload:
                block = {
                    "language": language,
                    "file": file,
                    "n": len(rows),
                    "ticks": int(payload["ticks"].sum()),
                    "sha": digest(path),
                }
            reject_overlaps(existing, held_hashes(bank(block)))
            blocks.append(block)
    if code != dependencies():
        raise ValueError("Changed extraction code")
    write_once(
        INPUTS,
        {
            "archives": archives,
            "code": code,
            "index": digest(INDEX),
            "rows": {k: sum(b["n"] for b in blocks if b["language"] == k) for k in LANGUAGES},
            "unique_new": sum(b["n"] for b in blocks),
            "blocks": blocks,
        },
    )
    print(len(blocks), sum(b["n"] for b in blocks), sum(b["ticks"] for b in blocks))


def manifest():
    record = committed(INPUTS)
    if (
        record["code"] != dependencies()
        or record["index"] != digest(INDEX)
        or record["rows"] != {k: SPEC[k]["rows"] for k in LANGUAGES}
        or record["unique_new"] != sum(record["rows"].values())
    ):
        raise ValueError("Evaluation source mismatch")
    index = json.loads(INDEX.read_bytes())
    if tuple(index) != ORDER:
        raise ValueError("Archive list changed")
    for a in ORDER:
        check_grid(a, [parse(a, name) for name in index[a]])
    for block, (language, file, rows) in zip(record["blocks"], slices(index), strict=True):
        path = ROOT / file
        tag = {
            "code": record["code"],
            "archives": record["archives"],
            "index": record["index"],
            "file": file,
        }
        if (
            block["file"] != file
            or block["language"] != language
            or block["n"] != len(rows)
            or block["sha"] != digest(path)
            or not cached(path, tag)
        ):
            raise ValueError("Sealed held batch changed")
    return record["blocks"]


def indices(language):
    if language not in LANGUAGES:
        raise ValueError("Unknown language")
    committed(PREDICTIONS)
    manifest()
    index = json.loads(INDEX.read_bytes())
    return [parse(a, n) for lang, _, rows in slices(index) if lang == language for a, n in rows]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["pull", "extract", "verify"])
    args = cli.parse_args()
    if args.action == "pull":
        require_seals()
        for item in ORDER:
            print(item, pull(item), flush=True)
    elif args.action == "extract":
        extract()
    else:
        print("verified", len(manifest()))
