from __future__ import annotations

import csv
import gzip
import hashlib
import io
import os
import shutil
import stat
import tarfile
import time
import wave
from collections import Counter
from pathlib import PurePosixPath

from scripts.reasoning_direct_store import ROOT, digest, file_hash, read, require, save, sha
from scripts.reasoning_styletalk import SOURCE, safe_open
from scripts.reasoning_styletalk_release import PLAN, SEAL, git_blob, plan, training_bytes

DESIGN = PLAN.with_name("audio_plan.json")
CENSUS = PLAN.with_name("census.json")
CENSUS_GUARD = PLAN.with_name("census_guard.json")
WORK = ROOT / "out/reasoning/styletalk/train_audio"
CHUNK = 2**18


def frozen(pin):
    require(file_hash(DESIGN) == pin, "audio_plan")
    config = read(DESIGN)
    for name, expected in config["git_blobs"].items():
        require(git_blob((ROOT / name).read_bytes()) == expected, "changed_audio_source")
    for path in (CENSUS, CENSUS_GUARD, SEAL):
        require(file_hash(path) == config["pins"][path.name], "changed_receipt")
    prior = plan(config["pins"][PLAN.name])
    seal = read(SEAL)
    require(seal["guard"]["ok"] and seal["training"]["usable"], "blocked_train")
    require(seal["guard"]["schema"] == digest(seal["training"]), "changed_train")
    census = read(CENSUS)
    require(census["passes_metadata_floor"] and read(CENSUS_GUARD)["ok"], "blocked_census")
    require(census["denominator"] == 342 and census["train_seal"] == file_hash(SEAL), "census")
    require(all(prior["source"]["recording"][key] == value for key, value in config["archive"].items()),
            "archive_plan")
    return config, prior


def logical_path(value):
    require(value and "\\" not in value and "\0" not in value, "bad_name")
    path = PurePosixPath(value)
    require(not path.is_absolute() and path.parts and ".." not in path.parts, "unsafe_name")
    require(str(path) == value and value.strip() == value, "noncanonical_name")
    forbidden = {"eval", "test", "held", "dev", "validation", "response", "responses", "res", "res_audio"}
    require(not any(component.casefold() in forbidden for component in path.parts[:-1]), "wrong_role")
    require(all(":" not in part and len(part) < 256 for part in path.parts), "bad_component")
    return path


def key_for(name):
    return sha(b"styletalk_current_v1\0" + str(name).encode())


def allowlist(payload, expected):
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    require(header.count("curr_audio_id") == 1, "column")
    index = header.index("curr_audio_id")
    wanted = {}
    for row in reader:
        require(len(row) == len(header), "row")
        path = logical_path(row[index])
        require(row[index] not in wanted, "ambiguous_id")
        require(path.suffix.lower() == ".wav", "unsupported_extension")
        wanted[row[index]] = key_for(row[index])
    require(len(wanted) == expected, "train_count")
    return wanted


class Limit:
    def __init__(self, source, maximum):
        self.source = source
        self.left = maximum

    def read(self, size):
        require(0 <= size <= CHUNK, "read_request")
        data = self.source.read(min(self.left + 1, size))
        self.left -= len(data)
        require(self.left >= 0, "expanded_size")
        return data


def member_key(name, wanted, prefixes):
    matches = [wanted[name[len(prefix):]] for prefix in prefixes
               if name.startswith(prefix) and name[len(prefix):] in wanted]
    require(len(matches) <= 1, "ambiguous_member")
    return matches[0] if matches else None


def visit(source, wanted, policy, receive):
    source.seek(0)
    with gzip.GzipFile(fileobj=source, mode="rb") as raw:
        bounded = Limit(raw, policy["expanded_bytes"])
        with tarfile.open(fileobj=bounded, mode="r|", bufsize=2**16) as archive:
            for number, member in enumerate(archive, 1):
                require(number <= policy["headers"], "header_count")
                require(0 <= member.size <= policy["member_bytes"], "member_size")
                key = member_key(member.name, wanted, policy["prefixes"])
                if key is not None:
                    require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not member.sparse, "not_regular")
                    require(member.size >= 44, "empty_clip")
                    receive(archive, member, key)
                archive.members.clear()
        while bounded.read(CHUNK):
            pass


def index_members(source, wanted, policy):
    selected = {}

    def select(archive, member, key):
        require(key not in selected, "duplicate_member")
        selected[key] = (member.offset_data, member.size, sha(member.name.encode()))

    visit(source, wanted, policy, select)
    require(len(selected) == len(wanted), "missing_train_member")
    require(sum(item[1] for item in selected.values()) <= policy["train_bytes"], "train_bytes")
    return selected


def pcm(data, policy):
    require(data[:4] == b"RIFF" and data[8:12] == b"WAVE", "wav_type")
    require(int.from_bytes(data[4:8], "little") + 8 == len(data), "riff_length")
    with wave.open(io.BytesIO(data), "rb") as reader:
        channels, width, rate, frames, encoding, _ = reader.getparams()
        require(encoding == "NONE" and channels in (1, 2) and width in (1, 2, 3, 4), "encoding")
        require(8000 <= rate <= 48000 and 0 < frames <= rate * policy["seconds"], "duration")
        samples = reader.readframes(frames + 1)
    require(len(samples) == frames * width * channels, "truncated_pcm")
    info = dict(channels=channels, width=width, rate=rate, frames=frames, sha256=sha(samples))
    return info, samples


def cache_members(source, wanted, selected, policy, folder):
    records = {}

    def consume(archive, member, key):
        require(key in selected and key not in records, "unknown_or_repeated_member")
        require(selected[key] == (member.offset_data, member.size, sha(member.name.encode())), "changed_member")
        with archive.extractfile(member) as file:
            raw = file.read(member.size + 1)
        require(len(raw) == member.size, "short_member")
        info, data = pcm(raw, policy)
        with (folder / (key + ".pcm")).open("xb") as output:
            output.write(data)
        records[key] = info

    visit(source, wanted, policy, consume)
    require(records.keys() == selected.keys(), "changed_index")
    return records


def fingerprint(source):
    info = os.fstat(source.fileno())
    require(stat.S_ISREG(info.st_mode), "archive_type")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def seal(source, expected):
    version = fingerprint(source)
    require(version[2] == expected["bytes"], "archive_size")
    source.seek(0)
    value = hashlib.file_digest(source, "sha256").hexdigest()
    require(value == expected["sha256"] and version == fingerprint(source), "archive_pin")
    return version


def summary(records):
    hashes = Counter((x["rate"], x["width"], x["channels"], x["sha256"]) for x in records.values())
    duplicate_rows = sum(n for n in hashes.values() if n > 1)
    return {
        "training_files": len(records),
        "distinct_pcm": len(hashes),
        "repeated_pcm_rows": duplicate_rows,
        "geometry_rate_width_channels": dict(Counter(
            f'{x["rate"]}_{x["width"]}_{x["channels"]}' for x in records.values()
        )),
        "seconds": round(sum(x["frames"] / x["rate"] for x in records.values()), 4),
        "complete_ticks_80ms": sum(x["frames"] * 25 // (x["rate"] * 2) for x in records.values()),
        "pcm_bytes": sum(x["frames"] * x["channels"] * x["width"] for x in records.values()),
        "collection": digest(records),
    }


def inventory(config, prior, folder):
    wanted = allowlist(training_bytes(prior), prior["train_rows"])
    path = SOURCE / "audio.tar.gz"
    require(path.resolve(strict=True) == path, "archive_link")
    policy = config["limits"]
    with open(path, "rb", opener=safe_open) as source:
        started = time.perf_counter()
        version = seal(source, config["archive"])
        checked = time.perf_counter()
        selected = index_members(source, wanted, policy)
        indexed = time.perf_counter()
        require(version == fingerprint(source), "changed_archive")
        required = sum(item[1] for item in selected.values()) + policy["disk_reserve"]
        require(shutil.disk_usage(folder).free >= required, "storage")
        staging = folder / "staging"
        staging.mkdir(mode=0o700)
        records = cache_members(source, wanted, selected, policy, staging)
        cached = time.perf_counter()
        require(seal(source, config["archive"]) == version, "replaced_archive")
        rechecked = time.perf_counter()
    save(staging / "manifest.json", records)
    result = summary(records)
    result["wall_ms"] = {
        name: round((end - start) * 1000, 2)
        for name, start, end in (
            ("verify", started, checked), ("index", checked, indexed),
            ("cache", indexed, cached), ("reverify", cached, rechecked)
        )
    }
    require(file_hash(staging / "manifest.json") == result["collection"], "manifest")
    staging.rename(folder / "current")
    return result
