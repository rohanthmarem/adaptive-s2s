import argparse
import csv
import hashlib
import io
import json
import re
import stat
import struct
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import PurePosixPath

from scripts import policy_sina_common as common


RELEASE = common.WORK / "release"
AUDIO = "sincerity-audio.zip"
PARTS = "sincerity-baseline-partitions.zip"
METADATA = "sincerity-metadata.csv"
LIMITS = {AUDIO: 512 << 20, PARTS: 1 << 20, METADATA: 1 << 20}
SCHEMA = frozenset("""
id item name file filename filepath recording recordings recordingid audio audiofile audioid
wav wavfile wavfilename wavid stimulus stimulusid sample sampleid instance instanceid number
index code clip clipid fileid idfile utterance utterances utteranceid utteranceno utterancetype
utt uttid utttype speaker speakers speakerid speakersid speakername spk spkr spkid spkrid
subject subjectid subj subjid participant participantid actor actorid voice voiceid gender
sex age language native nationality background duration seconds length
sentence sentenceid sentenceno sentencenumber sent sentid phrase phraseid text prompt
apology apologyid type style prosody prosodicstyle speakingstyle condition category
repetition rep repeat take takeid group set subset partition partitionid split splitid
csif sicv cv cvfold fold foldid folds fold1 fold2 fold3 partition1 partition2 partition3
mean std sd rating ratings annotators score scores target targets regression reg
groundtruth gold goldstandard gs gt sincerity sincerityrating sincerityscore sinceritymean
class classes binary classification label labels scale valence meanrating meanscore
""".split())


def spec():
    return json.loads(common.checked(common.PLAN, common.PLAN_SHA))


@contextmanager
def verified(directory, filename, expected):
    path = directory / filename
    if directory.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("P75 needs regular local release files")
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            total += len(chunk)
            if total > LIMITS[filename]:
                raise ValueError("P75 source exceeds its size bound")
            md5.update(chunk)
            sha256.update(chunk)
        actual = md5.hexdigest()
        if not total or actual != expected:
            raise ValueError("P75 source disagrees with the publisher digest")
        stream.seek(0)
        yield stream, {"bytes": total, "md5": actual, "sha256": sha256.hexdigest()}


def members(archive, audio):
    info = archive.infolist()
    if not 0 < len(info) <= 4096:
        raise ValueError("Unexpected ZIP member count")
    total = 0
    seen = set()
    usable = []
    ignored = Counter()
    for item in info:
        name = item.filename
        path = PurePosixPath(name)
        key = path.as_posix().casefold()
        kind = stat.S_IFMT(item.external_attr >> 16)
        if (
            not path.parts or path.is_absolute() or ".." in path.parts
            or name.rstrip("/") != path.as_posix() or "\\" in name or ":" in name
            or item.orig_filename != name or key in seen or item.flag_bits & 1
            or kind not in (0, stat.S_IFREG, stat.S_IFDIR)
            or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
        ):
            raise ValueError("Unsafe or duplicate ZIP member")
        seen.add(key)
        total += item.file_size
        if item.file_size > (32 << 20 if audio else 2 << 20) or total > (2 << 30 if audio else 8 << 20):
            raise ValueError("P75 archive exceeds decompression bounds")
        if item.is_dir():
            ignored["directories"] += 1
        elif "__MACOSX" in path.parts or path.name == ".DS_Store" or path.name.startswith("._"):
            ignored["apple_metadata"] += 1
        else:
            usable.append(item)
    return usable, {"members": len(info), "payloads": len(usable), "administrative": dict(ignored)}


def wav_header(stream, size):
    header = stream.read(12)
    if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise ValueError("Invalid RIFF header")
    limit = int.from_bytes(header[4:8], "little") + 8
    if limit != size:
        raise ValueError("Inconsistent RIFF length")
    fmt = None
    while stream.tell() + 8 <= min(limit, 1 << 20):
        tag, length = struct.unpack("<4sI", stream.read(8))
        if stream.tell() + length > limit:
            raise ValueError("Invalid RIFF chunk")
        if tag == b"data":
            if fmt is None:
                raise ValueError("Missing WAVE format")
            codec, channels, rate, byte_rate, align, bits = fmt
            if (
                not channels or not rate or not bits or bits % 8
                or align != channels * (bits // 8) or byte_rate != rate * align
                or not length or length % align
            ):
                raise ValueError("Inconsistent WAVE geometry")
            return (codec, rate, channels, bits), length // align
        if stream.tell() + length > 1 << 20:
            raise ValueError("Oversized WAVE header")
        payload = stream.read(length + (length % 2))
        if tag == b"fmt ":
            if fmt is not None or length < 16:
                raise ValueError("Invalid WAVE format")
            fmt = struct.unpack_from("<HHIIHH", payload)
    raise ValueError("No bounded WAVE payload")


def audio_summary(archive):
    payloads, report = members(archive, True)
    formats = Counter()
    stems = set()
    invalid = other = duplicates = 0
    for item in payloads:
        path = PurePosixPath(item.filename)
        if path.suffix.lower() != ".wav":
            other += 1
            continue
        stem = path.stem.casefold()
        duplicates += int(stem in stems)
        stems.add(stem)
        with archive.open(item) as stream:
            try:
                fmt, _ = wav_header(stream, item.file_size)
            except (ValueError, struct.error):
                invalid += 1
                continue
        formats[fmt] += 1
    return {
        **report,
        "wav": len(payloads) - other,
        "duplicate_stems": duplicates,
        "unrecognized_headers": invalid,
        "non_wav": other,
        "format_rate_channels_bits_count": [[*fmt, n] for fmt, n in sorted(formats.items())],
    }


def normalized(word):
    return re.sub("[^a-z0-9]", "", word.lower())


def layout(raw):
    if b"\0" in raw:
        return {"encoding": "binary"}
    try:
        value = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return {"encoding": "other"}
    first = next((line for line in value.splitlines() if line.strip()), "")
    if not first:
        return {"encoding": "empty"}
    options = (",", ";", "\t", "|")
    separator = max(options, key=first.count)
    header = None
    widths = Counter()
    blank = 0
    for row in csv.reader(io.StringIO(value, newline=""), delimiter=separator, strict=True):
        if not row or (len(row) == 1 and not row[0].strip()):
            blank += 1
            continue
        widths[len(row)] += 1
        if header is None:
            fields = [normalized(column) for column in row]
            header = [field if field in SCHEMA else None for field in fields]
    if header is None or len(header) > 256:
        raise ValueError("Empty or oversized P75 table")
    likely = sum(bool(field) for field in header) >= 2
    return {
        "encoding": "utf8",
        "delimiter": separator if first.count(separator) else "single_or_other",
        "nonblank_records": sum(widths.values()),
        "blank_records": blank,
        "width_counts": {str(k): v for k, v in sorted(widths.items())},
        "header_allowlist": header if likely else None,
        "after_likely_header": sum(widths.values()) - 1 if likely else None,
    }


def partitions_summary(archive):
    payloads, report = members(archive, False)
    groups = Counter()
    for item in payloads:
        path = PurePosixPath(item.filename)
        ext = path.suffix.lower()
        family = normalized(path.as_posix())
        roles = re.findall(r"csif|sicv|compare|cv[123]|fold[123]|train|dev|valid|test", family)
        desc = {
            "format": ext if ext in (".csv", ".txt", ".tsv", ".xlsx", ".arff", ".json", ".xls") else "other",
            "roles": sorted(set(roles)),
            "layout": layout(archive.read(item)),
        }
        groups[json.dumps(desc, sort_keys=True)] += 1
    return {**report, "groups": [dict(json.loads(key), files=n) for key, n in sorted(groups.items())]}


def inspect_release(directory, md5, audit):
    files = {}
    with verified(directory, METADATA, md5[METADATA]) as (stream, record):
        files[METADATA] = record
        metadata = layout(stream.read())
    with verified(directory, PARTS, md5[PARTS]) as (stream, record):
        files[PARTS] = record
        with zipfile.ZipFile(stream) as archive:
            partitions = partitions_summary(archive)
    with verified(directory, AUDIO, md5[AUDIO]) as (stream, record):
        files[AUDIO] = record
        with zipfile.ZipFile(stream) as archive:
            audio = audio_summary(archive)
    deltas = {}
    for key in ("table_1_clips", "release_and_section_2_5_implied_total"):
        count = audit[key]
        rows = metadata.get("after_likely_header")
        deltas[str(count)] = {"wav": audio["wav"] - count, "metadata": None if rows is None else rows - count}
    return {
        "stage": "schema_only_no_outcomes",
        "status": "hold_for_explicit_schema_binding",
        "files": files,
        "metadata": metadata,
        "partitions": partitions,
        "audio": audio,
        "delta_from_published_count": deltas,
    }


def inspect():
    plan = spec()
    sources = common.sources(__file__)
    report = inspect_release(RELEASE, plan["release"]["md5"], plan["reference_audit"])
    stamp = common.publish("source.json", {"sources": sources, **report})
    print(json.dumps({"sha256": stamp, "status": report["status"]}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["inspect"])
    parser.parse_args()
    try:
        inspect()
    except Exception as error:
        raise SystemExit(f"P75 inspection failed ({type(error).__name__}). Check source files and pins.") from None
