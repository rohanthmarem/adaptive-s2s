from __future__ import annotations

import csv
import hashlib
import json
import re
import tarfile
import zlib
from collections import Counter
from http.client import HTTPSConnection
from pathlib import Path

from .design import PRIVATE, SPEC, source

SLURP = "/pswietojanski/slurp/8eb16545762be97ace75334109d73824217311f1/dataset/slurp/"
ESC = "/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/"
GITHUB = "raw.githubusercontent.com"
COMMANDS = SPEC["commands"]["references"][-1].removeprefix("https://storage.googleapis.com")
COMMAND_SIZE = 182082353
WORDS = ("yes", "no", "up", "down", "left", "right", "stop", "go")
ENVIRONMENT = ("rain", "sea_waves", "clock_tick", "chainsaw")
EXAMPLES = {"audio-1497558430.flac", "audio-1501754435.flac", "audio-1504197928.flac"}


def rank(key):
    return source.sha((SPEC["seed"] + "/" + key).encode())


class Fetch:
    def __init__(self, cohort):
        self.home = PRIVATE / cohort / "prepare"
        self.limit = SPEC["payload_bytes"][cohort]
        self.total = 0
        self.http = {}

    def close(self):
        for connection in self.http.values():
            connection.close()

    def get(self, host, path, name, count, *, offset=None, total=None, etag=None):
        if self.total + count > self.limit or count < 1:
            raise ValueError("Payload budget")
        self.total += count
        target = self.home / name
        headers = {"Accept-Encoding": "identity", "User-Agent": "adaptive-s2s-research/1.0"}
        if offset is not None:
            headers["Range"] = f"bytes={offset}-{offset + count - 1}"
        with (self.home / "requests.jsonl").open("a") as journal:
            journal.write(json.dumps({
                "host": host, "path": path, "name": name, "offset": offset,
                "bytes": count, "total": total, "reserved": self.total,
            }) + "\n")
        if host not in self.http:
            self.http[host] = HTTPSConnection(host, timeout=12)
        connection = self.http[host]
        connection.request("GET", path, headers=headers)
        with connection.getresponse() as response:
            if offset is not None:
                source.validate_range(response.status, response.headers, offset, count, total)
            elif (
                response.status != 200 or response.getheader("Content-Encoding", "identity") != "identity"
                or int(response.getheader("Content-Length", count)) != count
            ):
                raise ValueError(f"Unexpected response {name} {response.status}")
            if etag and response.getheader("ETag", "").strip('"') != etag:
                raise ValueError("Archive revision changed")
            remaining = count
            with target.open("xb") as f:
                while remaining:
                    data = response.read(min(262144, remaining))
                    if not data:
                        raise ValueError("Incomplete response " + name)
                    f.write(data)
                    remaining -= len(data)
            if not response.isclosed():
                connection.close()
        return target

    def github(self, path, name, size, expected):
        target = self.get(GITHUB, path, name, size)
        if len(expected) == 40:
            h = hashlib.sha1(f"blob {size}\0".encode())
            with target.open("rb") as f:
                for data in iter(lambda: f.read(262144), b""):
                    h.update(data)
            observed = h.hexdigest()
        else:
            observed = source.digest(target)
        if observed != expected:
            raise ValueError("Source changed " + name)
        return target


def flac_size(header):
    if (
        len(header) < 42 or header[:4] != b"fLaC" or header[4] & 127
        or header[5:8] != b"\x00\x00\x22"
    ):
        return None
    data = int.from_bytes(header[18:26], "big")
    rate = data >> 44
    channels = 1 + ((data >> 41) & 7)
    samples = data & ((1 << 36) - 1)
    if channels != 1 or not 8000 <= rate <= 48000 or not rate <= 2 * samples <= 10 * rate:
        return None
    return [samples, rate]


def archive_files(path, output):
    decoder = zlib.decompressobj(31)
    with path.open("rb") as compressed, output.open("xb") as target:
        for chunk in iter(lambda: compressed.read(262144), b""):
            piece = decoder.decompress(chunk, 2**20)
            if decoder.unconsumed_tail or target.tell() + len(piece) > 80 * 2**20:
                raise ValueError("Unexpected expansion")
            target.write(piece)
    index = {}
    size = output.stat().st_size
    with tarfile.open(output, "r:") as tar, output.open("rb") as f:
        while tar.offset + 512 <= size:
            entry = tar.next()
            if entry is None or entry.offset_data + entry.size > size:
                break
            if not entry.isfile() or not re.fullmatch(r"slurp_real/audio--?[0-9]+\.flac", entry.name):
                continue
            name = Path(entry.name).name
            if name in EXAMPLES or not 42 <= entry.size <= 2**20:
                continue
            f.seek(entry.offset_data)
            geometry = flac_size(f.read(42))
            if geometry:
                if name in index:
                    raise ValueError("Duplicate FLAC")
                index[name] = (entry.offset_data, entry.size, geometry)
    return index


def slurp_eligible(train, metadata, index):
    rows = []
    with train.open() as f:
        for line in f:
            turn = json.loads(line)
            if turn["intent"] == "qa_maths":
                continue
            text = " ".join(turn["sentence"].lower().replace("’", "'").split()).rstrip(".!?")
            if not re.fullmatch(r"[a-z]+(?:'[a-z]+)*(?: [a-z]+(?:'[a-z]+)*){0,7}", text):
                continue
            for recording in turn["recordings"]:
                file = recording["file"]
                if file in index:
                    rows.append({
                        "file": file, "ref": text, "prompt": str(turn["slurp_id"]),
                        "kind": "brief" if len(text.split()) <= 3 else "regular",
                    })
    details = source.read(metadata)
    eligible = []
    for row in rows:
        info = details[row["prompt"]]["recordings"][row["file"]]
        speaker = str(info["usrid"]).split("-")[-1]
        if speaker.isdecimal() and int(speaker) > 0 and info["recid"] is not None:
            eligible.append(row | {"speaker": speaker, "recording": str(info["recid"])})
    return eligible


def slurp_select(eligible):
    used = {key: set() for key in ("file", "ref", "prompt", "recording")}
    owners = Counter()
    chosen = []
    for kind in ("brief", "regular"):
        rows = sorted(
            (r for r in eligible if r["kind"] == kind),
            key=lambda r: (r["speaker"] in owners, rank(r["file"])),
        )
        seen = set()
        for row in rows:
            speaker = row["speaker"]
            if speaker in seen or any(row[key] in values for key, values in used.items()):
                continue
            seen.add(speaker)
            owners[speaker] += 1
            for key, values in used.items():
                values.add(row[key])
            chosen.append(row.copy())
            if len(seen) == 32:
                break
        if len(seen) != 32:
            raise ValueError(f"Insufficient unique {kind} requests {len(seen)}")
    blocks = {}
    for kind in ("brief", "regular"):
        rows = [r for r in chosen if r["kind"] == kind]
        rows.sort(key=lambda r: (-owners[r["speaker"]], rank("block/" + r["speaker"])))
        for index, row in enumerate(rows):
            row["block"] = blocks.setdefault(row["speaker"], index % 2)
    return chosen


def slurp(fetch):
    train = fetch.github(SLURP + "train.jsonl", "train.jsonl", 12745012, "c7568b5661ea802c9e41204af3d30ef892dcd5c9")
    metadata = fetch.github(
        SLURP + "metadata.json", "metadata.json", 18473896, "7e5cdbe5f7dcc900fad8ca22aca1a0c249bb01fc"
    )
    compressed = fetch.get(
        "zenodo.org", "/records/4274930/files/slurp_real.tar.gz", "prefix.gz", 48 * 2**20,
        offset=0, total=3918185662,
    )
    archive = fetch.home / "prefix.tar"
    index = archive_files(compressed, archive)
    eligible = slurp_eligible(train, metadata, index)
    counts = {
        "metadata_eligible": dict(Counter(r["kind"] for r in eligible)),
        "eligible_speakers": {k: len({r["speaker"] for r in eligible if r["kind"] == k}) for k in ("brief", "regular")},
        "archive_duration_eligible": len(index), "prefix_sha256": source.digest(compressed),
        "train_sha256": source.digest(train), "metadata_sha256": source.digest(metadata),
    }
    source.freeze(fetch.home / "coverage.json", counts)
    rows = slurp_select(eligible)
    with archive.open("rb") as f:
        for r in rows:
            offset, size, r["geometry"] = index[r["file"]]
            f.seek(offset)
            with (fetch.home / r["file"]).open("xb") as output:
                output.write(f.read(size))
    return rows, counts


def directory(data):
    position = 0
    rows = []
    while position < len(data):
        values = source.CENTRAL.unpack_from(data, position)
        magic, _, _, flags, method, _, _, crc, length, raw, n, extra, comment, disk, _, _, offset = values
        position += source.CENTRAL.size
        path = data[position : position + n].decode("utf-8")
        position += n + extra + comment
        if magic != b"PK\x01\x02" or disk or position > len(data):
            raise ValueError("Invalid ZIP directory")
        m = re.fullmatch(r"mini_speech_commands/([a-z]+)/([0-9a-f]{8})_nohash_([0-9]+)\.wav", path)
        if m:
            if method not in (0, 8) or flags & 1 or not 0 < length <= 64000 or not 44 < raw <= 65536:
                raise ValueError("Invalid command member")
            rows.append({
                "file": Path(path).name, "path": path, "speaker": m[2], "ref": m[1],
                "kind": "brief", "offset": offset, "method": method, "size": length, "crc": crc, "raw": raw,
            })
    if Counter(r["ref"] for r in rows) != Counter({word: 1000 for word in WORDS}):
        raise ValueError("Changed command counts")
    if len({r["speaker"] for r in rows}) != 1750:
        raise ValueError("Changed speaker coverage")
    return rows


def command_select(rows):
    used = {"7846fd85", "1b88bf70", "8b775397"}
    chosen = []
    for word in WORDS:
        pool = sorted((r for r in rows if r["ref"] == word), key=lambda r: rank(r["path"]))
        picked = 0
        for row in pool:
            if row["speaker"] not in used:
                used.add(row["speaker"])
                chosen.append(row | {"block": picked % 2})
                picked += 1
                if picked == 8:
                    break
        if picked != 8:
            raise ValueError("Insufficient distinct command speakers")
    return chosen


def extract(data, row):
    magic, _, flags, method, _, _, _, _, _, n, extra = source.LOCAL.unpack_from(data)
    start = source.LOCAL.size
    pos = start + n + extra
    if (
        magic != b"PK\x03\x04" or flags & 1 or method != row["method"]
        or data[start : start + n].decode() != row["path"] or pos + row["size"] > len(data)
    ):
        raise ValueError("Changed local ZIP header")
    raw = data[pos : pos + row["size"]]
    if method == 8:
        decompressor = zlib.decompressobj(-15)
        raw = decompressor.decompress(raw, row["raw"] + 1)
        if not decompressor.eof or decompressor.unused_data or decompressor.unconsumed_tail:
            raise ValueError("Invalid DEFLATE member")
    if len(raw) != row["raw"] or zlib.crc32(raw) != row["crc"]:
        raise ValueError("Changed command WAV")
    return raw


def command_fetch(fetch, name, offset, size):
    return fetch.get(
        "storage.googleapis.com", COMMANDS, name, size, offset=offset,
        total=COMMAND_SIZE, etag="4b8a67bae2973844e84fa7ac988d1a44",
    )


def commands(fetch):
    central = command_fetch(fetch, "directory.bin", 180004164, 2078167)
    checksum = source.digest(central)
    if checksum != SPEC["commands"]["central_sha256"]:
        raise ValueError("Changed Mini Speech Commands generation")
    chosen = command_select(directory(central.read_bytes()))
    for i, row in enumerate(chosen):
        segment = command_fetch(fetch, f"range{i}.bin", row["offset"], row["size"] + 512)
        with (fetch.home / row["file"]).open("xb") as f:
            f.write(extract(segment.read_bytes(), row))
    return chosen, {"directory_sha256": checksum, "speakers": 1750, "commands": 8000}


def credit(file, license):
    stem = Path(file).stem
    for name in (stem.rsplit("-", 1)[0] + ".ogg", stem + ".ogg", file):
        if f"[{name}]" in license:
            return name
    raise ValueError("Missing ESC-10 attribution")


def negatives(fetch, cohort):
    metadata = fetch.github(
        ESC + "meta/esc50.csv", "esc50.csv", 93742, "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246"
    )
    license = fetch.github(
        ESC + "LICENSE", "LICENSE", 284523, "f6aec3a3283a2efdcbb1feff334adad7ab17c097bdec0cbb4eebdb9e16886074"
    ).read_text()
    with metadata.open() as f:
        rows = [r for r in csv.DictReader(f) if r["esc10"].casefold() == "true"]
    chosen = []
    used = set()
    for category in ENVIRONMENT:
        selected = 0
        for row in sorted((r for r in rows if r["category"] == category), key=lambda r: rank(r["filename"])):
            if row["src_file"] in used:
                continue
            used.add(row["src_file"])
            if selected // 2 == int(cohort == "commands"):
                file = row["filename"]
                if not re.fullmatch(r"[0-9]+-[0-9]+-[A-Z]-[0-9]+\.wav", file):
                    raise ValueError("Invalid ESC-10 filename")
                attribution = credit(file, license)
                fetch.get(GITHUB, ESC + "audio/" + file, file, 441044)
                chosen.append({
                    "file": file, "kind": "environment", "category": category,
                    "source": row["src_file"], "ref": "", "block": selected % 2, "attribution": attribution,
                })
            selected += 1
            if selected == 4:
                break
    if len(chosen) != 8:
        raise ValueError("Insufficient distinct ESC-10 clips")
    for kind in ("silence", "noise"):
        for i in range(4):
            chosen.append({"kind": kind, "index": i, "block": i % 2, "ref": "", "file": f"{cohort}-{kind}-{i}"})
    return chosen
