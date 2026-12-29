import gzip
import re
import stat
import struct
import tarfile
import zipfile
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from os import PathLike
from pathlib import Path

ROLES = {"anger": "anger", "angry": "anger", "disgust": "disgust", "disgusted": "disgust",
         "neutral": "neutral", "amused": "amused", "sleepiness": "sleepiness"}
QUARTET = ("anger", "amused", "disgust", "neutral")
PRIORITY = ("invalid_source", "source_label_mismatch", "duplicate_source", "repeated_channels",
            "shared_channel", "channels_mismatch", "rate_mismatch", "width_mismatch",
            "invalid_candidate", "absent", "ambiguous_speaker", "duplicate_official",
            "delivery_mismatch", "unknown_label", "role_mismatch", "id_mismatch")


@dataclass(frozen=True)
class Limits:
    members: int = 10000
    deliveries: int = 14
    wave_bytes: int = 32 << 20
    zip_bytes: int = 3 << 30
    gzip_bytes: int = 160 << 20
    tar_bytes: int = 768 << 20


@dataclass(frozen=True, repr=False)
class Identity:
    speaker: str | None
    issues: tuple[str, ...]
    matches: int
    rate: int | None
    channels: int | None
    bits: int | None
    frames: int | None
    archive_role: str | None
    member_role: str | None
    member_id: int | None


@dataclass(frozen=True, repr=False)
class _PCM:
    rate: int
    channels: int
    bits: int
    frames: int
    digest: bytes
    tracks: tuple[bytes, ...]


def _require(valid):
    if not valid:
        raise ValueError


def _label(pair):
    number, role = pair
    _require(type(number) is int and number > 0)
    return number, ROLES[role.casefold()]


def identify(speaker, member_name):
    name = member_name.rsplit("/", 1)[-1]
    row = re.fullmatch(r"([a-z]+)_[0-9]+-[0-9]+_([0-9]{1,6})\.wav", name.casefold())
    if row and row[1] in ROLES and int(row[2]) > 0:
        return _label((int(row[2]), row[1]))
    return None


def _pcm(blob):
    try:
        order = ">" if blob[:4] == b"RIFX" else "<"
        _require(blob[:4] in (b"RIFF", b"RIFX") and blob[8:12] == b"WAVE")
        _require(struct.unpack_from(order + "I", blob, 4)[0] + 8 == len(blob))
        pos, fmt, data = 12, None, None
        while pos < len(blob):
            tag, size = struct.unpack_from(order + "4sI", blob, pos)
            start = pos + 8
            pos = start + size + size % 2
            _require(pos <= len(blob))
            if tag == b"fmt ":
                _require(fmt is None and size in (16, 18, 40))
                fmt = blob[start:start + size]
            if tag == b"data":
                _require(fmt and data is None and size)
                data = blob[start:start + size]
        _require(fmt and data)
        kind, channels, rate, byte_rate, stride, bits = struct.unpack_from(order + "HHIIHH", fmt)
        if kind == 65534:
            _require(order == "<" and len(fmt) == 40)
            extra, valid, mask = struct.unpack_from("<HHI", fmt, 16)
            _require(extra == 22 and valid == bits and (not mask or mask.bit_count() == channels))
            _require(fmt[24:] == bytes.fromhex("0100000000001000800000aa00389b71"))
        else:
            _require(kind == 1 and fmt[16:] in (b"", b"\0\0"))
        width = bits // 8
        _require(bits in (8, 16, 24, 32) and 1 <= channels <= 32 and rate > 0)
        _require(byte_rate == rate * stride and stride == width * channels and not len(data) % stride)
        frames = len(data) // stride
        if order == ">" and width > 1:
            little = bytearray(len(data))
            for lane in range(width):
                little[lane::width] = data[width - lane - 1::width]
            data = little
        digest = sha256(data).digest()
        tracks = []
        if channels > 1:
            mono = bytearray(frames * width)
            for channel in range(channels):
                for lane in range(width):
                    mono[lane::width] = data[channel * width + lane::stride]
                tracks.append(sha256(mono).digest())
        return _PCM(rate, channels, bits, frames, digest, tuple(tracks) or (digest,))
    except (ValueError, struct.error):
        return None


def _path(name, directory=False):
    _require(not any(c in name for c in ("\\", ":", "\0")) and name.isprintable())
    name = name.removeprefix("./")
    if directory and name == ".":
        return name
    parts = name.split("/")
    _require(len(parts) <= 12 and all(p not in ("", ".", "..") for p in parts))
    return name


class _Bounded:
    def __init__(self, file, limit):
        self.file, self.left = file, limit

    def read(self, n):
        _require(n >= 0)
        data = self.file.read(min(n, self.left + 1))
        self.left -= len(data)
        _require(self.left >= 0)
        return data


def _exact(file, size):
    data = file.read(size)
    _require(len(data) == size)
    return data


def _delivery(source, speaker, scope, limits, counts):
    if isinstance(source, (PathLike, str)):
        path = Path(source)
        _require(not path.is_symlink() and path.is_file())
        source = path.open("rb")
    else:
        source = nullcontext(source)
    seen = set()
    with source as raw, gzip.GzipFile(fileobj=_Bounded(raw, limits.gzip_bytes), mode="rb") as gz:
        tar = _Bounded(gz, limits.tar_bytes)
        while True:
            header = _exact(tar, 512)
            if not any(header):
                _require(not any(_exact(tar, 512)))
                while tail := tar.read(65536):
                    _require(not any(tail))
                _require((limits.tar_bytes - tar.left) % 512 == 0)
                return
            info = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
            _require(info.type in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE))
            _require(not info.linkname and info.size >= 0 and (not info.isdir() or not info.size))
            name = _path(info.name, info.isdir())
            _require(name not in seen and len(seen) < limits.members)
            seen.add(name)
            wave = not info.isdir() and name.casefold().endswith(".wav")
            selected = wave and (scope is None or scope(speaker, name))
            _require(type(selected) is bool)
            if selected:
                _require(info.size <= limits.wave_bytes)
                yield name, _pcm(_exact(tar, info.size))
            else:
                counts["skipped"] += int(wave)
                remaining = info.size
                while remaining:
                    remaining -= len(_exact(tar, min(remaining, 65536)))
            _require(not any(_exact(tar, -info.size % 512)))


def _linked(z, links, limits):
    infos = z.infolist()
    _require(0 < len(infos) <= limits.members and len({i.filename for i in infos}) == len(infos))
    _require(all(stat.S_IFMT(i.external_attr >> 16) in (0, stat.S_IFREG, stat.S_IFDIR) for i in infos))
    result, seen, total = {}, set(), 0
    for number, group in links.items():
        _require(group)
        for role, name in group.items():
            key = _label((number, role))
            _require(key[1] in QUARTET)
            _require(key not in result and name not in seen and _path(name) == name)
            seen.add(name)
            info = z.getinfo(name)
            _require(info.orig_filename == name and name.casefold().endswith(".wav"))
            _require(stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG))
            _require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED))
            _require(not info.flag_bits & 1 and info.file_size <= limits.wave_bytes)
            total += info.file_size
            _require(total <= limits.zip_bytes)
            with z.open(info) as file:
                audio = _pcm(_exact(file, info.file_size))
                _require(not file.read(1))
            result[key] = audio, identify(None, name)
    _require(result)
    return result


def _audit(z, links, deliveries, scope, parser, limits):
    total = sum(len(group) for group in deliveries.values())
    _require(type(limits) is Limits and 0 < total <= limits.deliveries)
    _require(all(group and group.keys() <= set(QUARTET) for group in deliveries.values()))
    for key, limit in vars(Limits()).items():
        value = getattr(limits, key)
        _require(type(value) is int and 0 < value <= limit)
    _require(all(isinstance(s, str) and s.strip() == s and s for s in deliveries))
    _require(len({s.casefold() for s in deliveries}) == len(deliveries))
    source = _linked(z, links, limits)
    duplicates = Counter(p for p, _ in source.values() if p)
    catalog, formats, tracks = defaultdict(list), defaultdict(set), {}
    invalid = set()
    counts = Counter(source=len(source), deliveries=total, resolved=0, official=0,
                     skipped=0, invalid_official=0, unknown_official=0, repeated_channels=0)
    by_role = {role: Counter(archives=0, waves=0, valid_pcm=0, resolved=0) for role in QUARTET}
    by_speaker = Counter({speaker: 0 for speaker in deliveries})

    def index(p, linked=False):
        if linked or p.digest in formats:
            formats[p.digest].add((p.rate, p.channels, p.bits))
        counts["repeated_channels"] += int(len(set(p.tracks)) != p.channels)
        for digest in p.tracks:
            key = p.rate, p.bits, digest
            if linked:
                tracks.setdefault(key, p)
            if key in tracks and tracks[key] != p:
                tracks[key] = None

    for p, _ in source.values():
        if p:
            index(p, linked=True)
    for speaker, group in deliveries.items():
        for role, stream in group.items():
            by_role[role]["archives"] += 1
            for name, p in _delivery(stream, speaker, scope, limits, counts):
                label = parser(speaker, name)
                if label is not None:
                    label = _label(label)
                by_role[role]["waves"] += 1
                counts["official"] += 1
                counts["unknown_official"] += int(label is None)
                if p is None:
                    counts["invalid_official"] += 1
                    invalid.add(label)
                else:
                    by_role[role]["valid_pcm"] += 1
                    index(p)
                    if p in duplicates:
                        catalog[p].append((speaker, role, label))

    records, issues, groups = {}, Counter(), defaultdict(dict)
    for key, (p, expected) in source.items():
        flags = set()
        hits = catalog.get(p, ())
        speakers = {hit[0] for hit in hits}
        if expected != key:
            flags.add("source_label_mismatch")
        if p is None:
            flags.add("invalid_source")
        else:
            if not hits:
                flags.add("absent")
                if key in invalid:
                    flags.add("invalid_candidate")
            if duplicates[p] > 1:
                flags.add("duplicate_source")
            if len(set(p.tracks)) != p.channels:
                flags.add("repeated_channels")
            if any(tracks[p.rate, p.bits, t] is None for t in p.tracks):
                flags.add("shared_channel")
            for rate, channels, bits in formats[p.digest]:
                if p.rate != rate:
                    flags.add("rate_mismatch")
                if p.channels != channels:
                    flags.add("channels_mismatch")
                if p.bits != bits:
                    flags.add("width_mismatch")
        if len(speakers) > 1:
            flags.add("ambiguous_speaker")
        if len(hits) > len(speakers):
            flags.add("duplicate_official")
        for _, role, label in hits:
            if role != key[1]:
                flags.add("delivery_mismatch")
            if label is None:
                flags.add("unknown_label")
            else:
                if label[0] != key[0]:
                    flags.add("id_mismatch")
                if label[1] != key[1]:
                    flags.add("role_mismatch")
        speaker = None if flags else hits[0][0]
        details = (p.rate, p.channels, p.bits, p.frames) if p else (None,) * 4
        role, label = hits[0][1:] if len(hits) == 1 else (None, None)
        number, tone = label or (None, None)
        ordered = tuple(sorted(flags, key=PRIORITY.index))
        records[key] = Identity(speaker, ordered, len(hits), *details, role, tone, number)
        issues.update(flags)
        counts["exact_pcm"] += int(bool(hits))
        if speaker:
            counts["resolved"] += 1
            groups[key[0]][key[1]] = speaker
            by_role[key[1]]["resolved"] += 1
            by_speaker[speaker] += 1

    full = [len(set(row.values())) for row in groups.values() if len(row) == 4]
    pairs = sum(n * (n - 1) // 2 for row in groups.values() for n in Counter(row.values()).values())
    first = Counter(r.issues[0] for r in records.values() if r.issues)
    return {
        **counts, "unresolved": len(source) - counts["resolved"], "issues": dict(issues),
        "first_failure": dict(first), "per_delivery": {k: dict(v) for k, v in by_role.items()},
        "speaker_counts": sorted(by_speaker.values()), "same_speaker_pairs": pairs,
        "complete_groups": len(full), "single_speaker_groups": full.count(1),
        "mixed_speaker_groups": len(full) - full.count(1),
    }, records


def match(z, links, deliveries, *, scope=None, identify=identify, limits=Limits()):
    try:
        return _audit(z, links, deliveries, scope, identify, limits)
    except Exception:
        pass
    raise ValueError("PCM audit rejected")
