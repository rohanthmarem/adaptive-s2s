import argparse
import gzip
import hashlib
import json
import os
import stat
import struct
import tarfile
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

from scripts import v6_aeq_match as base
from scripts import v6_aeq_pcm as pcm
from scripts import v6_aeq_source as source

PLAN = source.EXP / "aeq_f64_plan.json"
RESULT = PLAN.with_name("aeq_f64.json")
LIMITS = pcm.Limits()
HEADER = struct.Struct("<4sI4s4sIHHIIHHH4sII4sI")


@dataclass(frozen=True, repr=False)
class Identity:
    rate: int
    frames: int
    sha: bytes


def parse(blob):
    if not HEADER.size < len(blob) <= LIMITS.wave_bytes:
        raise ValueError("Invalid float wave length")
    fields = HEADER.unpack_from(blob)
    rate = fields[7]
    frames = fields[14]
    expected = (
        b"RIFF",
        len(blob) - 8,
        b"WAVE",
        b"fmt ",
        18,
        3,
        1,
        rate,
        rate * 8,
        8,
        64,
        0,
        b"fact",
        4,
        frames,
        b"data",
        frames * 8,
    )
    if fields != expected or rate not in (16000, 44100) or HEADER.size + frames * 8 != len(blob):
        raise ValueError("Expected a single finite binary64 track")
    raw = memoryview(blob)[HEADER.size :]
    if not np.isfinite(np.frombuffer(raw, dtype="<f8")).all():
        raise ValueError("Invalid binary64 sample")
    return Identity(rate, frames, hashlib.sha256(raw).digest())


def read(blob):
    try:
        return parse(blob)
    except ValueError:
        return None


def official(stream):
    names = set()
    with gzip.GzipFile(fileobj=pcm._Bounded(stream, LIMITS.gzip_bytes), mode="rb") as compressed:
        tar = pcm._Bounded(compressed, LIMITS.tar_bytes)
        while True:
            header = pcm._exact(tar, 512)
            if not any(header):
                pcm._require(not any(pcm._exact(tar, 512)))
                while chunk := tar.read(65536):
                    pcm._require(not any(chunk))
                pcm._require((LIMITS.tar_bytes - tar.left) % 512 == 0)
                return
            info = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
            pcm._require(info.type in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE))
            pcm._require(not info.linkname and not (info.isdir() and info.size))
            name = pcm._path(info.name, info.isdir())
            pcm._require(
                name not in names
                and len(names) < LIMITS.members
                and 0 <= info.size <= LIMITS.wave_bytes
            )
            names.add(name)
            raw = pcm._exact(tar, info.size)
            pcm._require(not any(pcm._exact(tar, -info.size % 512)))
            if not info.isdir() and name.casefold().endswith(".wav"):
                yield name, raw


def linked(z, links):
    infos = z.infolist()
    pcm._require(
        0 < len(infos) <= LIMITS.members and len({i.filename for i in infos}) == len(infos)
    )
    seen = set()
    consumed = 0
    for n, roles in links.items():
        for role, name in roles.items():
            key = pcm._label((n, role))
            pcm._require(key == (n, role) and role in pcm.QUARTET and name not in seen)
            info = z.getinfo(name)
            pcm._require(
                name == pcm._path(name) == info.orig_filename and name.casefold().endswith(".wav")
            )
            pcm._require(not info.flag_bits & 1 and info.file_size <= LIMITS.wave_bytes)
            pcm._require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED))
            pcm._require(stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG))
            consumed += info.file_size
            pcm._require(consumed <= LIMITS.zip_bytes)
            seen.add(name)
            with z.open(info) as file:
                item = read(pcm._exact(file, info.file_size))
                pcm._require(not file.read(1))
            yield key, (item, pcm.identify(None, name))


def resolve(key, track, label, hits, copies, rates, invalid):
    flags = set()
    if label != key:
        flags.add("source_label_mismatch")
    if track is None:
        flags.add("invalid_source")
    else:
        if not hits:
            flags.add("absent")
        if key in invalid:
            flags.add("invalid_candidate")
        if copies[track.sha] > 1:
            flags.add("duplicate_source")
        if rates[track.sha] - {track.rate}:
            flags.add("rate_mismatch")
    speakers = {s for s, _, _ in hits}
    if len(speakers) > 1:
        flags.add("ambiguous_speaker")
    if len(hits) > len(speakers):
        flags.add("duplicate_official")
    for _, role, official_key in hits:
        if role != key[1]:
            flags.add("delivery_mismatch")
        if official_key is None:
            flags.add("unknown_label")
        else:
            if official_key[0] != key[0]:
                flags.add("id_mismatch")
            if official_key[1] != key[1]:
                flags.add("role_mismatch")
    speaker = None if flags else hits[0][0]
    details = (track.rate, 1, 64, track.frames) if track else (None,) * 4
    role, match_key = hits[0][1:] if len(hits) == 1 else (None, None)
    number, condition = match_key or (None, None)
    return pcm.Identity(
        speaker,
        tuple(sorted(flags, key=pcm.PRIORITY.index)),
        len(hits),
        *details,
        role,
        condition,
        number,
    )


def match(z, links, deliveries):
    source_rows = dict(linked(z, links))
    copies = Counter(p.sha for p, _ in source_rows.values() if p)
    rates = defaultdict(set)
    for p, _ in source_rows.values():
        if p:
            rates[p.sha].add(p.rate)
    invalid = set()
    hits = defaultdict(list)
    counts = Counter(official=0, invalid_official=0, unknown_official=0, invalid_source=0)
    by_rate = {r: Counter() for r in pcm.QUARTET}
    for speaker, group in deliveries.items():
        for role, stream in group.items():
            for name, raw in official(stream):
                track = read(raw)
                label = pcm.identify(speaker, name)
                counts["official"] += 1
                counts["unknown_official"] += int(label is None)
                if track is None:
                    counts["invalid_official"] += 1
                    invalid.add(label)
                elif track.sha in copies:
                    rates[track.sha].add(track.rate)
                    hits[track].append((speaker, role, label))
    answers = {}
    for key, (track, label) in source_rows.items():
        counts["invalid_source"] += int(track is None)
        if track:
            by_rate[key[1]][str(track.rate)] += 1
        answers[key] = resolve(key, track, label, hits.get(track, ()), copies, rates, invalid)
    return dict(counts) | {"rates_hz": {k: dict(v) for k, v in by_rate.items()}}, answers


def collect():
    spec = json.loads(PLAN.read_bytes(), object_pairs_hook=source.unique)
    plan, provenance, previous, files = base._configuration()
    for name, expected in spec["predecessor"].items():
        path = source.BASE / name
        pcm._require(not path.is_symlink() and source.digest(path) == expected)
        files[name] = expected
    for path in (
        PLAN,
        source.BASE / "scripts/v6_aeq_f64.py",
        source.BASE / "tests/test_v6_aeq_f64.py",
    ):
        files[str(path.relative_to(source.BASE))] = source.digest(path)
    with ExitStack() as stack:
        pin = previous["source"]
        archive = base._pinned(stack, source.ARCHIVE, pin["bytes"], pin["sha256"])
        deliveries, transcripts = base._official(stack, plan, provenance)
        with zipfile.ZipFile(archive) as z:
            counts, links = source.inspect(z)
            pcm._require(counts == previous["counts"] and len(links) == plan["count"])
            pcm._require(base._sha(z.read(source.JSON)) == previous["annotations"])
            pcm._require(base._sha(json.dumps(links, sort_keys=True).encode()) == previous["links"])
            rows = source.records(z)
            audit, identities = match(z, links, deliveries)
        pcm._require(len(identities) == plan["deliveries"])
        pcm._require(audit["official"] == spec["registered"]["wave_members"])
        pcm._require(
            all(
                f.tell() == os.fstat(f.fileno()).st_size
                for d in deliveries.values()
                for f in d.values()
            )
        )
        groups = base.assemble(rows, links, transcripts, identities)
    return {
        "schema": 1,
        "study": "aeq_f64",
        "files": files,
        "audio": audit,
        **base.summarize(groups),
        "transcript_transport": "HTTP",
        "transcript_authenticated": False,
        "spoken_words_verified": False,
        "model_access": False,
        "evaluation": False,
        "promotion": False,
    }, groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    pcm._require(not RESULT.is_symlink() and RESULT.is_file() == args.verify)
    report, _ = collect()
    raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.verify:
        pcm._require(raw == RESULT.read_bytes())
    else:
        with RESULT.open("xb") as f:
            pcm._require(f.write(raw) == len(raw))
    print(
        "verified" if args.verify else "recorded",
        report["deliveries"]["resolved"],
        report["pairs"]["joint_same"],
        source.digest(RESULT),
    )


if __name__ == "__main__":
    main()
