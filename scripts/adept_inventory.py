from __future__ import annotations

import hashlib
import math
import re
import stat
import struct
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from scripts.reasoning_direct_store import ROOT, digest, encode, file_hash, require, save, save_bytes, sha

WORK = ROOT / "out/reasoning/adept"
EXP = ROOT / "experiments/reasoning/adept"
DESIGN = EXP / "design.json"
SOURCE = WORK / "sealed/ADEPT.zip"
FAMILIES = {
    "syntacticphrasing": "syntax",
    "synctacticphrasing": "syntax",
    "syntacticphrase": "syntax",
    "syntactic": "syntax",
    "syntax": "syntax",
    "markedtonicity": "tonicity",
    "tonicity": "tonicity",
}
TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
LIMIT = 8 * 2**20


def normalize(text):
    value = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("‘", "'")
    return " ".join(TOKEN.findall(value))


def fingerprint(text):
    return sha(normalize(text).encode())


def validate_url(url):
    parsed = urlsplit(url)
    require(parsed.scheme == "https" and parsed.netloc == "zenodo.org", "archive_host")
    require(parsed.path in {
        "/records/5117102/files/ADEPT.zip",
        "/api/records/5117102/files/ADEPT.zip/content",
    } and not parsed.fragment and parsed.query in {"", "download=1"}, "archive_url")


class ZenodoOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify_stream(source, release):
    size = release["bytes"]
    data = bytearray()
    while chunk := source.read(min(262144, size + 1 - len(data))):
        data.extend(chunk)
        require(len(data) <= size, "archive_excess")
    require(len(data) == size, "archive_truncated")
    require(hashlib.md5(data, usedforsecurity=False).hexdigest() == release["md5"], "archive_md5")
    return data


def download(release):
    opener = build_opener(ProxyHandler({}), ZenodoOnly())
    for url in (release["url"], release["api_content"]):
        validate_url(url)
        try:
            response = opener.open(url, timeout=12)
        except HTTPError as exc:
            exc.close()
            if exc.code in {404, 500, 502, 503, 504} and url != release["api_content"]:
                continue
            raise
        with response:
            validate_url(response.geturl())
            require(response.status == 200, "archive_http")
            size = response.headers.get("Content-Length")
            require(size is None or size == str(release["bytes"]), "archive_length")
            return verify_stream(response, release)
    raise ValueError("archive_unavailable")


def acquire(release):
    require(SOURCE.resolve() == SOURCE, "archive_link")
    if SOURCE.exists():
        with SOURCE.open("rb") as handle:
            data = verify_stream(handle, release)
    else:
        data = download(release)
        save_bytes(SOURCE, data)
    checksum = sha(data)
    require(file_hash(SOURCE) == checksum and SOURCE.stat().st_mode & 0o077 == 0, "archive_store")
    save(SOURCE.with_suffix(".json"), {"sha256": checksum, "bytes": len(data), "md5": release["md5"]})
    return checksum


@dataclass(frozen=True)
class Wave:
    payload: bytes
    rate: int
    channels: int
    bits: int
    codec: int

    @property
    def pcm(self):
        return sha(self.payload)

    @property
    def frames(self):
        return len(self.payload) // (self.channels * (self.bits // 8))

    @property
    def key(self):
        return sha(b"adept-v1-blind\x00" + self.payload)

    def blind(self, text):
        return dict(key=self.key, text=text, rate=self.rate, channels=self.channels,
                    frames=self.frames, bits=self.bits, codec=self.codec)


def audio(raw):
    require(44 <= len(raw) <= LIMIT and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE", "wave_header")
    require(int.from_bytes(raw[4:8], "little") == len(raw) - 8, "wave_length")
    parts = {}
    i = 12
    while i < len(raw):
        require(i + 8 <= len(raw), "wave_chunk_header")
        tag, length = struct.unpack_from("<4sI", raw, i)
        i += 8
        require(i + length <= len(raw), "wave_chunk_truncated")
        if tag in (b"fmt ", b"data"):
            require(tag not in parts, "wave_duplicate")
            parts[tag] = raw[i:i + length]
        i += length + (length % 2 and i + length < len(raw))
    fmt = parts.get(b"fmt ", b"")
    payload = parts.get(b"data", b"")
    require(len(fmt) >= 16 and payload, "wave_parts")
    codec, channels, rate, per_second, block, bits = struct.unpack_from("<HHIIHH", fmt)
    if codec == 65534:
        require(len(fmt) >= 40 and fmt[26:40] == bytes.fromhex("000000001000800000aa00389b71"), "wave_subtype")
        codec = int.from_bytes(fmt[24:26], "little")
    require((codec == 1 and bits in (16, 24, 32)) or (codec == 3 and bits == 32), "wave_format")
    require(channels in (1, 2) and 8000 <= rate <= 96000 and block == channels * bits // 8, "wave_geometry")
    require(per_second == block * rate and len(payload) % block == 0 and any(payload), "wave_pcm")
    return Wave(payload, rate, channels, bits, codec)


def parts(info):
    name = info.orig_filename
    require(name == info.filename and "\\" not in name and "\x00" not in name and len(name) <= 1024, "zip_name")
    fields = name.removesuffix("/").split("/")
    require(not any(f in {"", ".", ".."} or ":" in f for f in fields), "zip_path")
    mode = stat.S_IFMT(info.external_attr >> 16)
    require(mode in (0, stat.S_IFREG, stat.S_IFDIR) and not info.flag_bits & 1, "zip_mode")
    return tuple(fields)


class InputsOnly(zipfile.ZipFile):
    def __init__(self, source):
        super().__init__(source)
        self.opened = Counter()

    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        require(mode == "r" and isinstance(name, zipfile.ZipInfo), "sealed_member")
        path = parts(name)
        require(len(path) >= 4 and path[-4] in {"wav_44khz", "txt"}, "sealed_member")
        kind = path[-4]
        require(re.sub("[^a-z0-9]", "", path[-3].casefold()) in FAMILIES, "sealed_family")
        require(path[-1].endswith(".wav" if kind == "wav_44khz" else ".txt"), "sealed_member")
        self.opened[kind] += 1
        return super().open(name, mode, pwd, force_zip64=force_zip64)


def index(archive):
    entries = archive.infolist()
    require(len(entries) <= 12000 and sum(info.file_size for info in entries) <= 512 * 2**20, "zip_size")
    roots, seen = [], set()
    tables = {"wav_44khz": {}, "txt": {}}
    for info in entries:
        name = parts(info)
        key = tuple(unicodedata.normalize("NFKC", x).casefold() for x in name)
        require(key not in seen, "zip_duplicate")
        seen.add(key)
        if info.is_dir() or any(x.startswith(".") or x == "__MACOSX" for x in name):
            continue
        if name[-1] == "adept_prompts.json":
            roots.append(name[:-1])
        if len(name) < 4 or name[-4] not in tables:
            continue
        kind, family, label, filename = name[-4:]
        topic = FAMILIES.get(re.sub("[^a-z0-9]", "", family.casefold()))
        if topic is None:
            continue
        suffix = ".wav" if kind == "wav_44khz" else ".txt"
        require(filename.endswith(suffix), "zip_extension")
        stem = filename.removesuffix(suffix)
        require(re.fullmatch(r"ad0[01]_[a-zA-Z0-9_-]{1,64}", stem), "zip_stem")
        require(0 < info.file_size <= (LIMIT if kind == "wav_44khz" else 8192), "zip_member_size")
        require(info.file_size <= 300 * info.compress_size, "zip_compression")
        token = name[:-4], topic, family, label, stem
        tables[kind][token] = info
    wav, txt = tables.values()
    require(len(roots) == 1 and wav and wav.keys() == txt.keys(), "zip_mirror")
    require(all(key[0] == roots[0] for key in wav), "zip_root")
    return {key[1:]: (wav[key], txt[key]) for key in wav}


@dataclass(frozen=True)
class Reading:
    actor: str
    topic: str
    stem: str
    label: str
    text: str
    wave: Wave
    supported: bool = True


def readings(archive, pairs):
    table = index(archive)
    counts = Counter((topic, stem[:4]) for topic, _, _, stem in table)
    target = {(t, a): 2 * pairs for t in ("syntax", "tonicity") for a in ("ad00", "ad01")}
    require(counts == target, "unexpected_family_counts")
    result = []
    for (topic, _, label, stem), (wav, txt) in table.items():
        value = audio(archive.read(wav))
        require(value.rate == 44100 and value.rate // 10 <= value.frames <= 30 * value.rate, "source_signal")
        if value.codec == 3:
            samples = memoryview(value.payload).cast("f")
            require(all(map(math.isfinite, samples)) and any(samples), "source_float")
        raw = archive.read(txt).decode("utf-8-sig")
        text = normalize(raw)
        supported = 0 < len(text.split()) <= 128 and not re.search(r"[\x00+=<>%$&@/]", raw)
        result.append(Reading(stem[:4], topic, stem, label, text, value, supported))
    return result


def cohort(rows, exposures):
    groups = defaultdict(list)
    excluded = defaultdict(set)
    by_stem = defaultdict(list)
    duplicates = Counter(r.wave.pcm for r in rows)
    for row in rows:
        key = fingerprint(row.text)
        groups[row.topic, row.actor, key].append(row)
        by_stem[row.topic, row.stem].append(row)
        if not row.supported:
            excluded[key].add("unsupported_text")
        if duplicates[row.wave.pcm] > 1:
            excluded[key].add("pcm_reused")
        for name, overlap in exposures.items():
            if key in overlap:
                excluded[key].add(name)
    for group in by_stem.values():
        if len({r.text for r in group}) > 1:
            for r in group:
                excluded[fingerprint(r.text)].add("stem_mismatch")
    for (_, _, key), group in groups.items():
        if len(group) != 2 or len({r.label for r in group}) != 2:
            excluded[key].add("not_two_distinct_readings")
    kept = []
    proof = []
    cells, shared = Counter(), Counter()
    for (topic, actor, key), group in groups.items():
        if excluded.get(key):
            continue
        kept.extend(group)
        cells[topic, actor] += 1
        shared[topic, key] += 1
        proof.append((key, actor, topic, sorted(r.wave.key for r in group)))
    summary = {
        "clips": len(rows),
        "unique_pcm": len(duplicates),
        "unique_scripts": len({k for _, _, k in groups}),
        "excluded_scripts_any": len(excluded),
        "excluded_scripts_by_cause": dict(Counter(tag for tags in excluded.values() for tag in tags)),
        "excluded_clips": len(rows) - len(kept),
        "eligible_scripts": len({r.text for r in kept}),
        "eligible_pairs": len(kept) // 2,
        "eligible_cells": {topic: {actor: cells[topic, actor] for actor in ("ad00", "ad01")}
                           for topic in ("syntax", "tonicity")},
        "two_actor_scripts": {t: sum(n == 2 for (topic, _), n in shared.items() if topic == t)
                              for t in ("syntax", "tonicity")},
        "pcm_set": digest(sorted(r.wave.pcm for r in rows)),
        "script_set": digest(sorted({fingerprint(r.text) for r in rows})),
        "pair_set": digest(sorted(proof)),
    }
    return sorted(kept, key=lambda r: r.wave.key), summary


def blind_files(rows):
    require(len({r.wave.key for r in rows}) == len(rows), "blind_duplicate")
    result = {}
    neutral = []
    for row in sorted(rows, key=lambda x: x.wave.key):
        result[row.wave.key + ".pcm"] = row.wave.payload
        neutral.append(row.wave.blind(row.text))
    result["manifest.json"] = encode(neutral)
    return result


def export(folder, files):
    require(folder.resolve() == folder, "blind_folder")
    folder.mkdir(mode=0o700, exist_ok=True, parents=True)
    require(folder.stat().st_mode & 0o077 == 0, "blind_permissions")
    require({p.name for p in folder.iterdir()} <= set(files), "blind_extra_files")
    for name, data in files.items():
        save_bytes(folder / name, data)
    expected = {k: sha(v) for k, v in files.items()}
    require({p.name: file_hash(p) for p in folder.iterdir()} == expected, "blind_store")
    return digest(expected)


def inventory(config):
    from scripts.adept_overlap import review

    release = config["release"]
    checksum = acquire(release)
    with InputsOnly(SOURCE) as archive:
        rows = readings(archive, config["pairs_per_actor_and_topic"])
        require(archive.opened == {"wav_44khz": len(rows), "txt": len(rows)}, "source_read_count")
    prior, overlap = review(rows, config)
    kept, counts = cohort(rows, overlap)
    blind = export(WORK / "blind", blind_files(kept))
    require(file_hash(SOURCE) == checksum, "changed_archive")
    return {
        "archive": checksum,
        "bytes": SOURCE.stat().st_size,
        "md5": release["md5"],
        "blind": blind,
        "cohort": counts,
        "crosswalk": prior,
        "audio_seconds": round(sum(r.wave.frames / r.wave.rate for r in kept), 4),
        "max_seconds": round(max((r.wave.frames / r.wave.rate for r in kept), default=0), 4),
        "formats": dict(Counter(f"{r.wave.codec}/{r.wave.channels}/{r.wave.bits}/{r.wave.rate}" for r in rows)),
        "members_opened": dict(archive.opened),
    }
