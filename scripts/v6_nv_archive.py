import argparse
import hashlib
import io
import json
import re
import tarfile
import time

import numpy as np

LEDGER = np.dtype([("row", "<i4"), ("ticks", "<i4"), ("pcm", "V32")])
AUDITED = np.dtype([*LEDGER.descr, ("samples", "<i4"), ("rate", "<i4")])
RATES = (16000, 44100, 48000)
TOLERANCE = 0.001


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows_for(path, keys):
    label = path.name.removesuffix(".tar.gz")
    pattern = re.compile(
        rf"(?:\./)?{re.escape(label)}/(MSP-PODCAST_(\d+))/(?:\1)_(\d+)\.wav"
    )
    with tarfile.open(path, "r|gz", bufsize=2**20) as source:
        while member := source.next():
            source.members.clear()
            if member.isdir():
                continue
            match = pattern.fullmatch(member.name)
            if not match or not member.isfile() or not 0 < member.size <= 16_000_000:
                raise ValueError(f"Unexpected audio path {member.name!r}")
            show, part = int(match[2]), int(match[3])
            if max(show, part) >= 2**32:
                raise ValueError("Invalid source identifier")
            key = (show << 32) | part
            pos = int(keys.searchsorted(np.uint64(key)))
            if pos >= len(keys) or int(keys[pos]) != key:
                yield None, None
                continue
            with source.extractfile(member) as stream:
                yield pos, stream.read()


def decode(raw):
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(raw)) as f:
        rate = f.samplerate
        if f.channels != 1 or rate not in RATES:
            raise ValueError("Unexpected audio format")
        x = f.read(dtype="float32")
        samples = len(x)
        if samples != len(f):
            raise ValueError("Incomplete waveform")
        if rate != 16000:
            import soxr

            x = soxr.resample(x, rate, 16000)
    if not np.isfinite(x).all() or len(x) < 1280:
        raise ValueError("Empty or invalid audio")
    return x[: len(x) // 1280 * 1280], samples, rate


def prepare(raw, seconds):
    x, samples, rate = decode(raw)
    if not np.isfinite(seconds) or abs(samples / rate - seconds) > TOLERANCE:
        raise ValueError("Unexpected audio duration or format")
    return x


def publish(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.save(f, value, allow_pickle=False)
    temp.replace(path)


def fields(table):
    return (table["show"].astype(np.uint64) << 32) | table["part"]


def convert(
    path,
    expected,
    table,
    folder,
    extract,
    shard_clips=1024,
    limit=None,
    *,
    audit_duration=False,
):
    if not re.fullmatch(r"part_\d+\.tar\.gz", path.name) or shard_clips < 1:
        raise ValueError("Invalid archive or chunk size")
    if path.stat().st_size != expected["bytes"] or sha(path) != expected["sha"]:
        raise ValueError("Bad archive checksum")
    folder.mkdir(exist_ok=True, parents=True)
    keys = fields(table)
    if np.any(keys[1:] <= keys[:-1]):
        raise ValueError("Expected a unique sorted recording index")
    consumed = np.zeros(len(table), dtype=bool)
    records = []
    batch = []
    shards = []
    excluded = 0
    start = time.monotonic()
    label = path.name.removesuffix(".tar.gz")

    def flush():
        dest = folder / f"{label}_{len(shards):04}.npy"
        frames = np.concatenate(batch)
        publish(dest, frames)
        shards.append(
            {
                "file": dest.name,
                "sha": sha(dest),
                "clips": len(batch),
                "ticks": len(frames),
            }
        )
        batch.clear()
        if len(shards) == 1 or len(shards) % 10 == 0:
            print(label, len(records), round(time.monotonic() - start, 1), flush=True)

    for i, content in rows_for(path, keys):
        if i is None:
            excluded += 1
            continue
        if consumed[i]:
            raise ValueError("Duplicate audio identifier in archive")
        consumed[i] = True
        if audit_duration:
            wave, samples, rate = decode(content)
            duration = (samples, rate)
        else:
            wave = prepare(content, table["seconds"][i])
            duration = ()
        x = extract(wave)[0].astype(np.float16)
        if x.shape != (len(wave) // 320, 42) or not np.isfinite(x).all():
            raise ValueError("Invalid features")
        records.append((i, len(wave) // 1280, hashlib.sha256(wave).digest(), *duration))
        batch.append(x.reshape(-1, 4, 42))
        if len(batch) == shard_clips:
            flush()
        if limit is not None and len(records) >= limit:
            break
    if batch:
        flush()
    index = folder / f"{label}_index.npy"
    publish(
        index,
        np.array(records, dtype=AUDITED if audit_duration else LEDGER),
    )
    return {
        "archive": path.name,
        "source": expected["sha"],
        "excluded": excluded,
        "kept": len(records),
        "index": index.name,
        "checksum": sha(index),
        "shards": shards,
        "limited": limit is not None,
    }


def checked(folder, name, digest):
    path = folder / name
    if path.parent != folder or not path.is_file() or sha(path) != digest:
        raise ValueError("Acoustic shard checksum mismatch")
    return path


def duration_errors(ledger, table):
    if ledger.dtype != AUDITED:
        raise ValueError("Expected per-clip sample counts and rate")
    rows = ledger["row"]
    samples = ledger["samples"].astype(np.int64)
    rates = ledger["rate"].astype(np.int64)
    expected = table["seconds"][rows]
    if (
        not np.isin(rates, RATES).all()
        or np.any(samples <= 0)
        or not np.isfinite(expected).all()
        or np.any(expected <= 0)
    ):
        raise ValueError("Invalid duration ledger")
    length = (samples * 16000 + rates // 2) // rates
    if (ledger["ticks"] <= 0).any() or not np.array_equal(
        length // 1280, ledger["ticks"]
    ):
        raise ValueError("Audio ticks disagree with the recorded frame count")
    return rows[np.abs(samples / rates - expected) > TOLERANCE]


def check_coverage(rows, size, expected_missing=0):
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or (rows < 0).any()
        or (rows >= size).any()
        or len(np.unique(rows)) != len(rows)
    ):
        raise ValueError("Duplicate or out of range segment")
    if expected_missing is None:
        return np.empty(0, dtype=np.intp)
    if expected_missing < 0 or len(rows) + expected_missing != size:
        raise ValueError("Incomplete release coverage")
    seen = np.zeros(size, dtype=bool)
    seen[rows] = True
    return np.flatnonzero(~seen)


def exclusions(rows, pcm, table, previous, *, duration_rows=(), missing_rows=()):
    if (
        not len(rows)
        or previous.ndim != 1
        or pcm.dtype != previous.dtype
        or pcm.dtype != np.dtype("V32")
        or len(rows) != len(pcm)
    ):
        raise ValueError("Invalid PCM ledger")
    group = table["phase"][rows]
    shows = table["show"][rows]
    keys, labels = np.unique(pcm, return_inverse=True)
    labels = labels.reshape(-1)
    count = np.zeros(len(keys), dtype=np.uint8)
    for phase in range(3):
        count[labels[group == phase]] += 1
    shared = np.unique(shows[count[labels] > 1])
    reused = np.unique(shows[np.isin(pcm, previous)])
    damaged = np.unique(table["show"][np.asarray(duration_rows, dtype=np.intp)])
    absent = np.unique(table["show"][np.asarray(missing_rows, dtype=np.intp)])
    eligible = np.flatnonzero(
        ~np.isin(shows, np.concatenate([shared, reused, damaged, absent]))
    )
    order = eligible[np.argsort(rows[eligible])]
    _, first = np.unique(labels[order], return_index=True)
    keep = np.zeros(len(pcm), dtype=bool)
    keep[order[first]] = True
    if len(np.unique(pcm[keep])) != keep.sum() or np.isin(pcm[keep], previous).any():
        raise ValueError("Incomplete decontamination")
    return keep, {
        "shared_shows": shared.tolist(),
        "prior_shows": reused.tolist(),
        "duration_shows": damaged.tolist(),
        "duration_rows": sorted(map(int, duration_rows)),
        "missing_rows": sorted(map(int, missing_rows)),
        "missing_shows": absent.tolist(),
        "repeated": len(eligible) - len(first),
        "dropped": len(keep) - len(first),
    }


def verify(
    folder, manifests, table, complete=True, previous=None, *, expected_missing=0
):
    parts = []
    for info in manifests:
        if info["limited"] and complete:
            raise ValueError("Partial archive coverage")
        index = np.load(
            checked(folder, info["index"], info["checksum"]), allow_pickle=False
        )
        if len(index) != info["kept"] or (index["ticks"] <= 0).any():
            raise ValueError("Invalid batch metadata")
        start = 0
        for shard in info["shards"]:
            path = checked(folder, shard["file"], shard["sha"])
            data = np.load(path, mmap_mode="r", allow_pickle=False)
            stop = start + shard["clips"]
            n = shard["ticks"]
            if (
                data.shape != (n, 4, 42)
                or data.dtype != np.float16
                or stop > len(index)
                or n != index["ticks"][start:stop].sum()
            ):
                raise ValueError("Misaligned acoustic shard")
            start = stop
        if start != len(index):
            raise ValueError("Incomplete shard membership")
        parts.append(index)
    combined = np.concatenate(parts)
    rows = combined["row"]
    if expected_missing is None or (
        expected_missing
        and (not complete or previous is None or combined.dtype != AUDITED)
    ):
        raise ValueError("Missing rows require a complete audited release")
    missing = check_coverage(rows, len(table), expected_missing if complete else None)
    bad = duration_errors(combined, table) if combined.dtype == AUDITED else ()
    if previous is not None:
        keep, audit = exclusions(
            rows,
            combined["pcm"],
            table,
            previous,
            duration_rows=bad,
            missing_rows=missing,
        )
        return {
            "rows": rows,
            "ticks": combined["ticks"],
            "keep": keep,
            "audit": audit,
            "ledger": combined,
        }
    if len(bad):
        raise ValueError("Mismatched durations require recording quarantine")
    order = combined["pcm"].argsort()
    phase = table["phase"][rows[order]]
    signatures = combined["pcm"][order]
    if np.any((signatures[1:] == signatures[:-1]) & (phase[1:] != phase[:-1])):
        raise ValueError("Audio crosses recording partitions")
    return {"rows": rows, "ticks": combined["ticks"]}


def local(part, limit):
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from scripts.v6_nv_extended import CONFIG, OUTPUT

    name = f"part_{part}.tar.gz"
    path = OUTPUT / "download" / name
    receipt = CONFIG["archives"][name]
    if sha(OUTPUT / "expanded.npy") != CONFIG["blind_index"]:
        raise ValueError("Index mismatch")
    index = np.load(OUTPUT / "expanded.npy", mmap_mode="r")
    folder = OUTPUT / (f"trial-{part}-{limit}" if limit else "packs")
    report = convert(
        path,
        receipt,
        index,
        folder,
        extract_causal_frames,
        CONFIG["shard_clips"],
        limit,
    )
    previous = OUTPUT / "previous.npy"
    prior = np.load(previous) if previous.is_file() else None
    view = verify(folder, [report], index, complete=False, previous=prior)
    if "audit" in view:
        print(view["audit"])
    (folder / f"part_{part}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(view["rows"]), view["ticks"].sum(), report["excluded"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", type=int)
    cli.add_argument("--limit", type=int)
    options = cli.parse_args()
    local(options.part, options.limit)
