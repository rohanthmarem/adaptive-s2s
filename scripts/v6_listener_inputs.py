import csv
import hashlib
import io
import wave
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import v6_italian_data as italy
from scripts.v6_cache import cached, digest, save

ROOT = Path("out/encoder_v6/listener_growth/inputs")
EXP = italy.EXP
PLAN = EXP / "listener_growth_plan.json"
LOCK = EXP / "listener_growth_inputs.json"
COUNTS = {"cremad": 1476, "ravdess": 300, "italian": 1334, "emodb": 281}
ARCHIVES = {
    "emodb.zip": (
        "emodb/",
        535,
        "1beeeee9276a43ab0c81fce3954ed7827afb677d2be5a336ac1ccac05e360155",
    ),
    "emodb2.zip": (
        "emodb_2.0/",
        816,
        "6a6601666f4c40fefa1285b06ef3e064165f391f5a0ff2271c9849578c14170b",
    ),
}
META = "db.files.csv"


def pcm_hash(raw):
    with wave.open(io.BytesIO(raw), "rb") as stream:
        n = stream.getnframes()
        data = stream.readframes(n)
        if (
            not n
            or stream.getsampwidth() != 2
            or stream.getnchannels() != 1
            or stream.getframerate() != 16000
            or len(data) != 2 * n
        ):
            raise ValueError("Invalid mono PCM")
        return hashlib.sha256(data).hexdigest()


def difference(old, new, first, second, n):
    extra = sorted(new.keys() - old.keys())
    if (
        len(extra) != n
        or len({second[k] for k in new}) != len(new)
        or any(new.get(k) != old[k] or first[k] != second[k] for k in old)
        or any({new[k][i] for k in extra} != {r[i] for r in old.values()} for i in range(2))
    ):
        raise ValueError("Changed metadata or duplicate waveforms across EmoDB versions")
    return extra


def german(name):
    prefix, count, sha = ARCHIVES[name]
    path = Path("out/encoder_v6/external_ser") / name
    if digest(path) != sha:
        raise ValueError("Unexpected EmoDB archive")
    with ZipFile(path) as source:
        with source.open(prefix + META) as handle:
            rows = list(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8-sig")))
        files = {r["file"]: (r["speaker"], r["transcription"]) for r in rows}
        names = [
            s.removeprefix(prefix)
            for s in source.namelist()
            if s.startswith(prefix + "wav/") and s.endswith(".wav")
        ]
        if (
            len(rows) != count
            or len(names) != count
            or len(files) != count
            or set(names) != files.keys()
            or any(len({r[i] for r in files.values()}) != 10 for i in range(2))
        ):
            raise ValueError("Unexpected EmoDB recording inventory")
        hashes = {k: pcm_hash(source.read(prefix + k)) for k in files}
    return path, files, hashes


def additional():
    _, old, first = german("emodb.zip")
    path, new, second = german("emodb2.zip")
    files = difference(old, new, first, second, COUNTS["emodb"])
    return path, files, new, second


def take(ticks, frames, mask):
    if (
        ticks.ndim != 1
        or ticks.dtype.kind not in "iu"
        or (ticks <= 0).any()
        or frames.shape != (int(ticks.sum()) * 4, 42)
        or mask.shape != ticks.shape
        or mask.dtype.kind != "b"
    ):
        raise ValueError("Misaligned feature mask")
    return {
        "ticks": ticks[mask].astype(np.int32),
        "frames": frames[np.repeat(mask, ticks * 4)].astype(np.float32),
    }


def english_inputs():
    from scripts import v6_transfer_score as release

    rows, data, ids = release.cohort()
    for domain in ("cremad", "ravdess"):
        cohort = [(r, i) for r, i in zip(rows, ids, strict=True) if r["corpus"] == domain]
        names = [r["id"] for r, _ in cohort]
        ticks = np.array([r["n_ticks"] for r, _ in cohort], np.int32)
        frames = np.concatenate([data[i, : r["n_ticks"] * 4] for r, i in cohort])
        yield domain, names, {"frames": frames.astype(np.float32), "ticks": ticks}


def italian_files(z, files):
    with z.open("emozionalmente/metadata/split/test.csv") as stream:
        keep = {
            r["file_name"] for r in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
        }
    names = [f for f in files if f in keep]
    if len(names) != len(keep) or len(keep) != COUNTS["italian"]:
        raise ValueError("Unexpected Italian split")
    return names


def italian_inputs():
    with italy.archive() as z:
        files = italy.order(z)
        ids = italian_files(z, files)
    wanted = set(ids)
    groups = []
    for path, block, _ in italy.source(files):
        mask = np.asarray([name in wanted for name in block])
        if mask.any():
            with np.load(path, allow_pickle=False) as data:
                groups.append(take(data["ticks"], data["frames"], mask))
    return "italian", ids, {k: np.concatenate([g[k] for g in groups]) for k in ("ticks", "frames")}


def german_inputs():
    from adaptive_s2s.causal_prosody import extract_causal_frames

    path, files, _, _ = additional()
    with ZipFile(path) as archive:
        data = italy.frames(
            (archive.read(ARCHIVES[path.name][0] + f) for f in files), extract_causal_frames
        )
    return "emodb", files, {k: data[k] for k in ("ticks", "frames")}


def panels():
    yield from english_inputs()
    yield italian_inputs()
    yield german_inputs()


def source():
    return {
        "plan": digest(PLAN),
        "loader": digest(Path(__file__)),
        "features": digest(Path("src/adaptive_s2s/causal_prosody.py")),
        "decoder": digest(Path(italy.__file__)),
        "reference": digest(Path("scripts/v6_transfer_score.py")),
        "archives": {name: row[2] for name, row in ARCHIVES.items()},
        "published": "https://zenodo.org/records/17651657",
        "paper": "https://www.isca-archive.org/interspeech_2025/burkhardt25_interspeech.pdf",
        "overlap": {"same_pcm": 535, "same_speakers": 10, "same_scripts": 10, "added_pcm": 281},
    }


def file(domain):
    if domain not in COUNTS:
        raise ValueError("Invalid domain")
    return ROOT / (domain + ".npz")


def validate(domain, raw):
    n = COUNTS[domain]
    if set(raw) != {"frames", "ticks"}:
        raise ValueError("Only timing and frame features enter the model")
    ticks = raw["ticks"]
    if (
        ticks.dtype != np.int32
        or ticks.shape != (n,)
        or (ticks <= 0).any()
        or raw["frames"].dtype != np.float32
        or raw["frames"].shape != (int(ticks.sum()) * 4, 42)
        or not np.isfinite(raw["frames"]).all()
    ):
        raise ValueError("Missing or invalid acoustic inputs")


def build():
    from scripts.v6_nv_hold import write_once

    manifest = source()
    parts = {}
    for domain, ids, batch in panels():
        validate(domain, batch)
        if len(ids) != COUNTS[domain] or len(set(ids)) != len(ids):
            raise ValueError("Split identities do not match")
        path = file(domain)
        identity = manifest | {
            "domain": domain,
            "n": len(ids),
            "rows": italy.key(ids),
            "ticks": int(batch["ticks"].sum()),
        }
        if not cached(path, identity):
            if LOCK.exists():
                raise ValueError("Locked input disappeared")
            save(path, identity, batch)
        with np.load(path, allow_pickle=False) as z:
            if any(not np.array_equal(z[k], v) for k, v in batch.items()):
                raise ValueError("Cache differs from recordings")
        parts[domain] = {"inputs": identity, "sha": digest(path)}
        print(domain, len(ids), identity["ticks"], flush=True)
    if set(parts) != set(COUNTS):
        raise ValueError("Incomplete study")
    write_once(LOCK, parts)


def load(domain, manifest):
    record = manifest[domain]
    info = record["inputs"]
    path = file(domain)
    if (
        set(manifest) != set(COUNTS)
        or info["domain"] != domain
        or info["n"] != COUNTS[domain]
        or any(info[k] != v for k, v in source().items())
        or not cached(path, info)
        or digest(path) != record["sha"]
    ):
        raise ValueError("Changed model inputs")
    with np.load(path, allow_pickle=False) as z:
        batch = dict(z)
    validate(domain, batch)
    return batch


if __name__ == "__main__":
    build()
