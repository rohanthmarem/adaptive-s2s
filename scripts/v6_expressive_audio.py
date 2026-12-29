import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import soxr

from scripts import v6_expressive_pairs as pairs
from scripts.v6_cache import digest


ROOT = Path(__file__).resolve().parents[1] / "out/encoder_v6/expressive_pairs"
SEAL = "audio_seal.json"
PLAN_BLOB = "a96f8834e14b257bc5e72f0357045e017236573c"
READER_BLOB = "fae17ba086df3b841144b6b4ec9ec29d3d1b6196"
HELD = {"primary": (214, 251, 284, 307), "extended": (200, 239, 275, 307)}
SOURCE_RATE = 48000
RATE = 16000
MAX_BLOB = 32 << 20
MAX_SEAL = 8 << 20


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, blob):
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode()
    if hashlib.sha1(header + data, usedforsecurity=False).hexdigest() != blob:
        raise ValueError("Different Stage A source or plan")
    return sha(data)


def population(root):
    plan = pinned(pairs.PLAN, PLAN_BLOB)
    reader = pinned(Path(pairs.__file__), READER_BLOB)
    raw = pairs.verified_transcripts(root / "read_transcriptions.txt", pairs.SPEC["transcripts"])
    takes, _ = pairs.collect(raw.decode("utf-8").splitlines())
    targets, panels = {}, {}
    for name, styles in pairs.PANELS.items():
        groups, _ = pairs.matched(takes, styles)
        held = []
        for actor in pairs.ACTORS:
            train, test = pairs.fold(groups, actor)
            if len(train) + len(test) != len(groups):
                raise ValueError("Stage A lexical purge changed")
            held.append(len(test))
        if tuple(held) != HELD[name]:
            raise ValueError("Stage A speaker coverage changed")
        panels[name] = {"groups": len(groups), "held": held, "sha256": pairs.fingerprint(groups)}
        for group in groups:
            for uid, style in zip(group.recordings, styles, strict=True):
                expected = (group.actor, style, group.text_sha256)
                if name == "extended" and style != "happy":
                    if targets.get(uid) != expected:
                        raise ValueError("Extended readings are not nested")
                elif uid in targets:
                    raise ValueError("Repeated selected recording")
                else:
                    targets[uid] = expected
    return targets, {
        "plan_sha256": plan,
        "reader_sha256": reader,
        "audio_reader_sha256": digest(Path(__file__)),
        "transcripts_sha256": sha(raw),
        "parquet": pairs.SPEC["parquet"],
        "panels": panels,
        "source_rate": SOURCE_RATE,
        "target_rate": RATE,
        "dtype": "<f4",
        "resample": "soxr_HQ_unpadded",
        "versions": {
            "numpy": np.__version__, "pyarrow": pa.__version__, "soundfile": sf.__version__,
            "libsndfile": sf.__libsndfile_version__, "soxr": soxr.__version__,
        },
    }


def pcm_digest(x):
    if x.dtype != np.float32 or x.ndim != 1 or not x.size or not np.isfinite(x).all() or np.ptp(x) == 0:
        raise ValueError("Invalid or constant waveform")
    return sha(np.ascontiguousarray(x, dtype="<f4"))


def decode(blob):
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_BLOB:
        raise ValueError("Missing or oversized speech payload")
    with sf.SoundFile(io.BytesIO(blob)) as audio:
        if (
            audio.channels != 1 or audio.samplerate != SOURCE_RATE
            or audio.format not in ("WAV", "WAVEX", "FLAC")
            or audio.subtype not in ("PCM_16", "PCM_24", "PCM_32")
            or not 0 < audio.frames <= SOURCE_RATE * 120
        ):
            raise ValueError("Expected bounded mono lossless 48 kHz PCM")
        x = audio.read(dtype="float32")
        if x.size != audio.frames:
            raise ValueError("Short source waveform")
        encoding = f"{audio.format}/{audio.subtype}"
    source_sha = pcm_digest(x)
    pcm = soxr.resample(x, SOURCE_RATE, RATE, quality="HQ")
    if abs(3 * pcm.size - x.size) > 1:
        raise ValueError("Resampling changed duration")
    return {
        "encoding": encoding,
        "bytes_sha256": sha(blob),
        "native_sha256": source_sha,
        "frames": int(x.size),
        "pcm_sha256": pcm_digest(pcm),
        "samples": int(pcm.size),
    }, pcm


def shard_path(root, index):
    return root / "audio" / f"train-{index:05d}-of-00012.parquet"


@contextmanager
def verified_table(root, index):
    path = shard_path(root, index)
    expected = pairs.SPEC["parquet"]["sha256"][index]
    if not path.is_file() or not 0 < path.stat().st_size < 1024**3:
        raise ValueError(f"Missing or oversized shard {index}")
    with path.open("rb") as stream:
        initial = os.fstat(stream.fileno())
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Shard {index} hash mismatch")
        stream.seek(0)
        with pq.ParquetFile(stream, memory_map=False, pre_buffer=False) as table:
            yield table
            final = path.stat()
            if not os.path.samestat(initial, final) or initial.st_ctime_ns != final.st_ctime_ns:
                raise ValueError(f"Shard {index} changed during validation")


def positions(table, group, targets, seen):
    selected = {}
    count = 0
    fields = ["id", "speaker_id", "style", "text"]
    for batch in table.iter_batches(batch_size=128, row_groups=[group], columns=fields, use_threads=False):
        for row in batch.to_pylist():
            uid = row["id"]
            if not isinstance(uid, str) or not uid:
                raise ValueError("Missing Parquet ID")
            speaker = row["speaker_id"]
            text = row["text"]
            source = uid
            if row["style"] == "longform" and uid in targets:
                actor, style, transcript = targets[uid]
                if (
                    actor != speaker or style != "default" or uid != f"{actor}_default_00001"
                    or not isinstance(text, str) or not text.strip()
                    or sha(text.strip().encode()) == transcript
                ):
                    raise ValueError("Invalid longform alias")
                source = (uid, "longform", sha(text.strip().encode()))
            elif uid in targets:
                if not isinstance(text, str) or (
                    speaker, row["style"], sha(text.strip().encode())
                ) != targets[uid]:
                    raise ValueError("Selected speaker, style or exact transcript changed")
                selected[count] = sha(uid.encode())
            if source in seen:
                raise ValueError("Duplicate Parquet recording")
            seen.add(source)
            count += 1
    if count != table.metadata.row_group(group).num_rows:
        raise ValueError("Incomplete metadata row group")
    return selected


def extract(table, shard, group, selected):
    batches = table.iter_batches(batch_size=1, row_groups=[group], columns=["audio"], use_threads=False)
    last = max(selected)
    for offset, batch in enumerate(batches):
        if offset not in selected:
            continue
        if batch.num_rows != 1 or batch.nbytes > MAX_BLOB:
            raise ValueError("Unexpected audio batch")
        audio = batch.column(0)[0].as_py()
        if not isinstance(audio, dict):
            raise ValueError("Missing audio record")
        info, pcm = decode(audio.get("bytes"))
        yield {"position": [shard, group, offset], "uid_sha256": selected[offset], **info}, pcm
        if offset == last:
            return
    raise ValueError("Incomplete audio row group")


def scan(root, targets, shard=None, progress=False):
    spec = pairs.SPEC["parquet"]
    indexes = range(len(spec["sha256"]))
    if shard is not None:
        if type(shard) is not int or shard not in indexes:
            raise ValueError("Unknown shard")
        indexes = [shard]
    seen, total = set(), 0
    for index in indexes:
        with verified_table(root, index) as table:
            total += shard_path(root, index).stat().st_size
            for group in range(table.num_row_groups):
                selected = positions(table, group, targets, seen)
                if selected:
                    yield from extract(table, index, group, selected)
        if progress:
            print(f"Verified {index + 1}/{len(indexes)} shards", file=sys.stderr, flush=True)
    if shard is None and (total != spec["total_bytes"] or len(seen) != spec["rows"]):
        raise ValueError("Unexpected Parquet population or byte count")


def validate_records(records, targets):
    ids = {sha(uid.encode()) for uid in targets}
    if len(records) != len(targets) or {r["uid_sha256"] for r in records} != ids:
        raise ValueError("Incomplete matched recording coverage")
    for field in ("bytes_sha256", "native_sha256", "pcm_sha256"):
        if len({r[field] for r in records}) != len(records):
            raise ValueError(f"Duplicate recordings by {field}")
    locations = [tuple(r["position"]) for r in records]
    shards = len(pairs.SPEC["parquet"]["sha256"])
    if locations != sorted(set(locations)) or any(
        len(p) != 3 or any(type(i) is not int or i < 0 for i in p) or p[0] >= shards
        for p in locations
    ):
        raise ValueError("Invalid, duplicate or reordered source positions")


def publish(path, manifest):
    payload = (json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if len(payload) > MAX_SEAL:
        raise ValueError("Oversized audio seal")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return sha(payload)


def build(root=ROOT, progress=False):
    if (root / SEAL).exists():
        raise FileExistsError("Existing audio seal, use verify with the original digest")
    targets, source = population(root)
    records = [r for r, _ in scan(root, targets, progress=progress)]
    validate_records(records, targets)
    manifest = {"source": source, "records": records}
    fingerprint = publish(root / SEAL, manifest)
    return fingerprint, manifest


def load(root, fingerprint):
    path = root / SEAL
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_SEAL:
        raise ValueError("Invalid audio seal")
    with path.open("rb") as stream:
        raw = stream.read(MAX_SEAL + 1)
    if len(raw) > MAX_SEAL or sha(raw) != fingerprint:
        raise ValueError("Audio seal hash mismatch")
    manifest = json.loads(raw)
    targets, source = population(root)
    if manifest["source"] != source:
        raise ValueError("Different audio source, protocol or decoder")
    validate_records(manifest["records"], targets)
    return manifest, targets


def replay(root, manifest, targets, shard=None, progress=False):
    expected = (r for r in manifest["records"] if shard is None or r["position"][0] == shard)
    actual = scan(root, targets, shard, progress)
    for saved, (current, pcm) in zip(expected, actual, strict=True):
        if saved != current:
            raise ValueError("Changed source position or PCM")
        yield current["pcm_sha256"], pcm


def iter_pcm(fingerprint, root=ROOT, *, shard=None):
    manifest, targets = load(root, fingerprint)
    yield from replay(root, manifest, targets, shard)


def summary(fingerprint, manifest):
    records = manifest["records"]
    return {
        "seal_sha256": fingerprint,
        "transcripts_sha256": manifest["source"]["transcripts_sha256"],
        "panels": manifest["source"]["panels"],
        "clips": len(records),
        "encoding": Counter(r["encoding"] for r in records),
        "source_rate": SOURCE_RATE,
        "target_rate": RATE,
        "samples": sum(r["samples"] for r in records),
        "max_samples": max(r["samples"] for r in records),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate and seal matched Expresso reads offline")
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("seal")
    commands.add_parser("verify").add_argument("sha256")
    args = parser.parse_args(argv)
    if args.command == "seal":
        fingerprint, manifest = build(args.root, progress=True)
    else:
        fingerprint = args.sha256
        manifest, targets = load(args.root, fingerprint)
        for _ in replay(args.root, manifest, targets, progress=True):
            pass
    print(json.dumps(summary(fingerprint, manifest), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
