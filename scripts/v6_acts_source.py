import argparse
import hashlib
import io
import re
import subprocess
import tarfile
import tempfile
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.v6_cache import digest
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

ROOT = Path("out/encoder_v6/acts")
ARCHIVE = ROOT / "source" / "speech.rar"
PLAN = Path("experiments/encoder_v6/acts_audio_plan.json")
SPEC = PLAN.with_name("reasoning_acts_plan.json")
LEDGER = PLAN.with_name("acts_inputs.json")
DIRECTORY = "Statements, Questions, and Exclamations"
EXT = {"Wave": "wav", "Raw Data": "ogg", "image": "png", "Matrix": "Matrix"}
ACTS = {"S": "Statements", "Q": "Questions", "E": "Exclamations"}
SAMPLES = 15360
SPLITS = ("train", "held")
FORMATS = {(16000, 1), (16000, 2), (48000, 1)}


def sha(raw):
    return hashlib.sha256(raw).digest()


def inventory(names):
    files = {k: set() for k in EXT}
    cells = {}
    for path in names:
        parts = path.split("/")
        if len(parts) <= 4 and parts[0] == DIRECTORY and "." not in parts[-1]:
            continue
        if len(parts) != 5:
            raise ValueError("Unexpected folder structure")
        root, kind, act, phrase, leaf = parts
        stem, _, suffix = leaf.rpartition(".")
        if (
            root != DIRECTORY
            or kind not in EXT
            or suffix != EXT[kind]
            or path in files[kind]
        ):
            raise ValueError("Unknown format or duplicate path")
        files[kind].add(path)
        if kind == "Wave":
            match = re.fullmatch(r"([0-9])([SQE])([FM][0-9]{3})", stem)
            if not match:
                raise ValueError("Unknown Wave key")
            n, c, key = match.groups()
            p = int(n) or 10
            if act != ACTS[c] or phrase != str(p):
                raise ValueError("Folder and label disagree")
            cells[path] = key, p, c
    keys = Counter()
    for path, (key, _, _) in cells.items():
        if all(
            path[:-3].replace("/Wave/", f"/{k}/") + EXT[k] in paths
            for k, paths in files.items()
        ):
            keys[key] += 1
    full = sorted(
        (k for k, count in keys.items() if count == 30),
        key=lambda k: sha(("P54-actor-v1:" + k).encode("ascii")),
    )
    return full, cells


@dataclass(frozen=True)
class Cell:
    name: str
    actor: int
    phrase: int
    act: int
    split: str
    row_id: bytes


def selection(keys, cells, n_train):
    by_key = {k: i for i, k in enumerate(keys)}
    rows = []
    for name, (key, p, c) in cells.items():
        actor = by_key.get(key)
        if actor is None or (actor < n_train) != (p <= 6):
            continue
        row_id = sha(f"P54-cell-v1:{key}:{p}:{c}".encode("ascii"))
        rows.append(
            Cell(
                name,
                actor,
                p,
                "SQE".index(c),
                "train" if actor < n_train else "held",
                row_id,
            )
        )
    if len(rows) != n_train * 18 + (len(keys) - n_train) * 12 or len(
        {x.row_id for x in rows}
    ) != len(rows):
        raise ValueError("Missing or duplicate selected take")
    return sorted(rows, key=lambda x: x.row_id)


def whole(group, include):
    _, inverse, count = np.unique(group, return_counts=True, return_inverse=True)
    if not np.all(count == 3):
        raise ValueError("Incomplete triplet")
    return (np.bincount(inverse, weights=include) == 3)[inverse]


def kernel():
    n = np.arange(-31, 32)
    taps = np.sinc((2 * 7200 / 48000) * n) * np.hamming(63)
    return taps / taps.sum()


LOWPASS = kernel()


@dataclass(frozen=True)
class Audio:
    rate: int
    channels: int
    pcm: bytes
    samples: np.ndarray | None

    @property
    def native(self):
        return (self.rate, self.channels) == (16000, 1)


def decode(raw):
    with wave.open(io.BytesIO(raw)) as w:
        rate, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        if (rate, ch) not in FORMATS or w.getsampwidth() != 4 or n < 1 or n > rate * 2:
            raise ValueError("Unexpected WAV header")
        pcm = w.readframes(n)
        if len(pcm) != 4 * ch * n:
            raise ValueError("Truncated waveform")
    end = SAMPLES * (rate // 16000)
    result = None
    if n >= end:
        x = np.frombuffer(pcm, "<i4", count=ch * end).reshape(end, ch)
        mono = x.mean(axis=1, dtype=np.float64) / (2**31)
        if rate == 48000:
            mono = np.convolve(mono, LOWPASS)[2:end:3]
        result = mono.astype("<f4")
    return Audio(rate, ch, sha(pcm), result)


class Unique:
    def __init__(self):
        self.known = {"WAV": set(), "PCM": set(), "prefix": set()}

    def add(self, raw, clip):
        keys = {"WAV": sha(raw), "PCM": clip.pcm}
        if clip.samples is not None:
            keys["prefix"] = sha(clip.samples)
        for k, value in keys.items():
            if value in self.known[k]:
                raise ValueError(f"Repeated {k} in selected cells")
            self.known[k].add(value)


def signature():
    config = committed(PLAN)
    if (
        pin(SPEC) != config["protocol_sha256"]
        or config["release"]["rar_sha256"]
        != committed(SPEC)["sources"]["archive_sha256"]
    ):
        raise ValueError("Different act trial")
    return {
        "spec": pin(SPEC),
        "plan": pin(PLAN),
        "source": pin(Path("scripts/v6_acts_source.py")),
    }


def verified(archive):
    release = committed(PLAN)["release"]
    if (
        archive.is_symlink()
        or archive.stat().st_size != release["rar_bytes"]
        or digest(archive) != release["rar_sha256"]
    ):
        raise ValueError("Wrong SQEBSP v1 archive")


def catalogue(archive):
    verified(archive)
    listing = subprocess.check_output(
        ["/usr/bin/bsdtar", "-tf", str(archive)], stdin=subprocess.DEVNULL, text=True
    )
    full, cells = inventory(listing.splitlines())
    spec = committed(SPEC)["split"]
    totals = Counter((p, c) for _, p, c in cells.values())
    grid = [[totals[p, c] for c in "SQE"] for p in range(1, 11)]
    if (
        grid != committed(PLAN)["headers"]["statements_questions_exclamations"]
        or len({k for k, _, _ in cells.values()}) != spec["raw_keys"]
        or Counter(k[0] for k in full) != spec["retained"]
    ):
        raise ValueError("Changed release grid")
    return selection(full, cells, spec["train"]["stop"]), set(cells)


def audio_files(archive, expected):
    command = [
        "/usr/bin/bsdtar",
        "-cf",
        "-",
        "--format",
        "ustar",
        "--include",
        "*/Wave/*/*.wav",
        "@" + str(archive),
    ]
    left = set(expected)
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL
    ) as job:
        try:
            with tarfile.open(fileobj=job.stdout, mode="r|", bufsize=65536) as stream:
                for member in stream:
                    if (
                        not member.isreg()
                        or member.name not in left
                        or not 40 < member.size <= 1024 * 1024
                    ):
                        raise ValueError("Unlisted or repeated WAV")
                    left.remove(member.name)
                    yield member.name, stream.extractfile(member).read()
            if job.wait(timeout=15) or left:
                raise ValueError("Incomplete SQEBSP read")
        finally:
            if job.poll() is None:
                job.kill()


def convert(rows, files, destination):
    index = {x.name: i for i, x in enumerate(rows)}
    native = np.zeros(len(rows), dtype=bool)
    valid = np.zeros_like(native)
    seen = Unique()
    formats = Counter()
    short = 0
    with destination.open("xb") as f:
        f.truncate(len(rows) * SAMPLES * 4)
        for name, raw in files:
            clip = decode(raw)
            formats[clip.rate, clip.channels] += 1
            short += clip.samples is None
            if name not in index:
                continue
            i = index.pop(name)
            seen.add(raw, clip)
            native[i] = clip.native
            if clip.samples is not None:
                valid[i] = True
                f.seek(i * SAMPLES * 4)
                f.write(clip.samples)
        if index:
            raise ValueError("Incomplete conversion")
        group = np.array([x.actor * 16 + x.phrase for x in rows])
        good = whole(group, valid)
        for i in np.flatnonzero(valid & ~good):
            f.seek(int(i) * SAMPLES * 4)
            f.write(bytes(SAMPLES * 4))
    headers = {
        "PCM32LE": [[r, c, n] for (r, c), n in sorted(formats.items())],
        "below_960ms": short,
    }
    return good, whole(group, native), headers


def tables(rows, valid, native):
    packed = np.frombuffer(b"".join(x.row_id for x in rows), np.uint8).reshape(
        len(rows), 32
    )
    return {
        "id": packed,
        "actor": np.array([x.actor for x in rows], "<i4"),
        "phrase": np.array([x.phrase for x in rows], "u1"),
        "valid": valid,
        "native": native,
        "act": np.array([x.act for x in rows], "u1"),
    }


def store(directory, rows, files):
    pcm = directory / "mono.f32"
    valid, native, headers = convert(rows, files, pcm)
    expected = committed(PLAN)["headers"]
    if any(expected[k] != v for k, v in headers.items()):
        raise ValueError("Changed source formats")
    meta = tables(rows, valid, native)
    for k, v in meta.items():
        with (directory / (k + ".npy")).open("xb") as out:
            np.save(out, v, allow_pickle=False)
    details = {}
    for split in SPLITS:
        chosen = np.array([x.split == split for x in rows])
        size = int(chosen.sum())
        if size != committed(SPEC)["split"][split]["rows"]:
            raise ValueError("Inconsistent split")
        details[split] = {
            "rows": size,
            "usable": int((chosen & valid).sum()),
            "native_usable": int((chosen & native & valid).sum()),
        }
    return {
        "headers": headers,
        "counts": details,
        "unique": ["WAV", "PCM", "available_prefix"],
        "files": digests(directory),
    }


def digests(directory):
    return {p.name: digest(p) for p in sorted(directory.iterdir())}


def sealed():
    report = committed(LEDGER)
    if report["binding"] != signature() or report["files"] != digests(ROOT / "inputs"):
        raise ValueError("Unsealed speech inputs")
    return report


def prepare(replay):
    binding = signature()
    if replay:
        prior = sealed()
    elif LEDGER.exists() or (ROOT / "inputs").exists():
        raise FileExistsError("Speech inputs already created")
    rows, names = catalogue(ARCHIVE)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp) / "packs"
        dest.mkdir(mode=0o700)
        result = store(dest, rows, audio_files(ARCHIVE, names)) | {"binding": binding}
        if signature() != binding:
            raise ValueError("Source changed mid-conversion")
        if replay:
            if prior != result:
                raise ValueError("Waveform replay mismatch")
        else:
            dest.rename(ROOT / "inputs")
            write_once(LEDGER, result)
    print(
        "verified" if replay else "prepared",
        result["counts"],
        result["files"]["mono.f32"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "replay"])
    prepare(parser.parse_args().stage == "replay")
