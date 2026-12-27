from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import struct
from datetime import UTC, datetime
from http.client import HTTPSConnection
from pathlib import Path
from uuid import UUID

ROOT = Path("experiments/decode/live_asr/gamma/efficient/vctk")
PRIVATE = Path("out/decode/live_asr/gamma/efficient/vctk")
RAW = PRIVATE / "ranges"
PLAN = ROOT / "protocol.json"
STAGE = PRIVATE / "staging.json"
PROVENANCE = ROOT / "source.json"
RANGES = ROOT / "ranges.json"
HOST = "datashare.ed.ac.uk"
API = "/server/api/core"
CENTRAL = struct.Struct("<4s6H3I5H2I")
LOCAL = struct.Struct("<4s5H3I2H")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def freeze(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


SPEC = read(PLAN)
SOURCE = SPEC["sources"]
COHORT = SPEC["cohort"]


def allowed():
    if datetime.now(UTC) < datetime.fromisoformat(SOURCE["earliest_network_utc"]):
        raise SystemExit("Outside authorized collection window")


def validate_range(status, headers, start, length, size):
    expected = f"bytes {start}-{start + length - 1}/{size}"
    if (
        status != 206
        or headers.get("Content-Range") != expected
        or int(headers.get("Content-Length", length)) != length
        or headers.get("Content-Encoding", "identity") != "identity"
        or start < 0
        or not 0 < length < size
        or start + length > size
    ):
        raise ValueError(f"Rejected CSTR range, status {status}, expected {expected}")


class CSTR:
    def __init__(self):
        allowed()
        RAW.mkdir(exist_ok=True, parents=True)
        self.journal = PRIVATE / "payload.jsonl"
        self.reserved = 0
        if self.journal.exists():
            self.reserved = sum(json.loads(line)["max"] for line in self.journal.read_text().splitlines())
        self.http = HTTPSConnection(HOST, timeout=12)

    def get(self, key, path, limit, interval=None):
        file = RAW / key
        receipt = file.with_suffix(".json")
        if receipt.exists():
            record = read(receipt)
            if record["path"] != path or record["sha256"] != digest(file) or record["range"] != interval:
                raise ValueError("Changed CSTR bytes or provenance")
            return file
        if self.reserved + limit > SOURCE["payload_limit"]:
            raise SystemExit("CSTR payload limit reached")
        headers = {"Accept-Encoding": "identity", "User-Agent": "adaptive-s2s-academic-eval/1"}
        if interval:
            start, size = interval
            headers["Range"] = f"bytes={start}-{start + limit - 1}"
        else:
            headers["Accept"] = "application/hal+json, application/json"
        with self.journal.open("a") as f:
            f.write(json.dumps({"time": datetime.now(UTC).isoformat(), "key": key, "max": limit}) + "\n")
        self.reserved += limit
        self.http.request("GET", path, headers=headers)
        response = self.http.getresponse()
        try:
            if interval:
                validate_range(response.status, response.headers, start, limit, size)
            elif response.status != 200 or int(response.headers.get("Content-Length", limit)) > limit:
                raise ValueError(f"Rejected CSTR metadata {path} status {response.status}")
            data = response.read(limit)
            if (interval and len(data) != limit) or (not interval and len(data) == limit):
                raise ValueError("Truncated or excessive CSTR response")
            with file.open("xb") as output:
                output.write(data)
            freeze(receipt, {
                "sha256": sha(data), "bytes": len(data), "path": path, "range": interval,
                "etag": response.headers.get("ETag"), "modified": response.headers.get("Last-Modified"),
            })
            return file
        finally:
            response.close()

    def description(self):
        def metadata(key, path):
            return read(self.get(key, API + path, 128000))

        item = SOURCE["item"]
        bundles = metadata("bundles", f"/items/{item}/bundles")["_embedded"]["bundles"]
        (bundle,) = [str(UUID(x["uuid"])) for x in bundles if x["name"] == "ORIGINAL"]
        data = metadata("bitstreams", f"/bundles/{bundle}/bitstreams")["_embedded"]["bitstreams"]
        (record,) = [x for x in data if x["name"] == SOURCE["archive"]]
        stream = str(UUID(record["uuid"]))
        size = record["sizeBytes"]
        if (
            size != SOURCE["size_bytes"] or stream != SOURCE["bitstream"]
            or record["checkSum"] != {"checkSumAlgorithm": "MD5", "value": SOURCE["cstr_reported_md5"]}
        ):
            raise ValueError("Unexpected archive identity")
        return {
            "host": HOST, "item": item, "bundle": bundle, "archive": record["name"], "bytes": size,
            "bitstream": stream, "checksum": record["checkSum"],
            "path": f"{API}/bitstreams/{stream}/content",
        }

    def fetch(self, archive, start, length):
        size = archive["bytes"]
        if not 0 <= start < size or not 0 < length <= min(size - start, 45_000_000):
            raise ValueError("Out-of-bounds byte range")
        return self.get(f"{start}-{length}", archive["path"], length, [start, size])


def directory_span(tail, size):
    end = tail.rfind(b"PK\x05\x06")
    if (
        end < 20 or end + 22 > len(tail) or tail[end - 20:end - 16] != b"PK\x06\x07"
        or end + 22 + struct.unpack_from("<H", tail, end + 20)[0] != len(tail)
    ):
        raise ValueError("Expected single ZIP64 directory")
    _, disk, location, disks = struct.unpack_from("<4sIQI", tail, end - 20)
    i = location - (size - len(tail))
    if i < 0 or disk != 0 or disks != 1:
        raise ValueError("Unexpected ZIP64 location")
    sig, _, _, _, a, b, count, total, length, offset = struct.unpack_from("<4sQ2H2I4Q", tail, i)
    if sig != b"PK\x06\x06" or a or b or not 80000 < count == total < 300000 or offset + length != location:
        raise ValueError("Unexpected ZIP64 directory")
    return offset, length, count


def extended_offset(extra):
    while len(extra) >= 4:
        tag, n = struct.unpack_from("<2H", extra)
        if tag == 1 and n == 8:
            return struct.unpack_from("<Q", extra, 4)[0]
        extra = extra[4 + n:]
    raise ValueError("Missing ZIP64 member location")


def candidate(filename):
    name = filename.removeprefix("VCTK-Corpus-0.92/")
    if name == "speaker-info.txt":
        return "speakers"
    match = re.fullmatch(
        r"(txt|wav48_silence_trimmed)/(p\d{3})/\2_(001|002)(\.txt|_mic1\.flac)", name
    )
    if match is None or match[2] in COHORT["exclude"]:
        return None
    if (match[1] == "txt") != (match[4] == ".txt"):
        raise ValueError("Unexpected CSTR member")
    return name.split("/")[-1]


def entries(stream, count):
    selected = {}
    for _ in range(count):
        header = CENTRAL.unpack(stream.read(CENTRAL.size))
        sig, _, _, flags, method, _, _, crc, packed, size, n, k, c, disk, _, _, start = header
        if sig != b"PK\x01\x02" or disk:
            raise ValueError("Invalid ZIP directory entry")
        name = stream.read(n).decode("utf-8")
        extra = stream.read(k)
        stream.seek(c, 1)
        key = candidate(name)
        if key is None:
            continue
        if (
            key in selected or method not in (0, 8) or flags & 1 or n > 128
            or not 0 < packed < 1_500_000 or not 0 < size < 1_500_000
        ):
            raise ValueError("Unsupported or duplicate member")
        selected[key] = {
            "name": name, "method": method, "crc32": crc, "packed": packed, "size": size,
            "start": extended_offset(extra) if start == 0xFFFFFFFF else start,
            "length": LOCAL.size + n + 96 + packed,
        }
    if stream.read(1):
        raise ValueError("Unexpected trailing directory bytes")
    return selected


def index(client):
    archive = client.description()
    size = archive["bytes"]
    tail = client.fetch(archive, size - 1024, 1024)
    start, length, count = directory_span(tail.read_bytes(), size)
    directory = client.fetch(archive, start, length)
    with directory.open("rb") as stream:
        selected = entries(stream, count)
    if "speakers" not in selected or not 256 < len(selected) < 460:
        raise ValueError(f"Unexpected CSTR candidate inventory {len(selected)}")
    if any(m["start"] + m["packed"] >= start for m in selected.values()):
        raise ValueError("Member overlaps central directory")
    return {
        "archive": archive, "entries": count, "tail_sha256": digest(tail),
        "directory_sha256": digest(directory), "directory_span": [start, length], "members": selected,
        "metadata_sha256": {key: digest(RAW / key) for key in ("bundles", "bitstreams")},
        "last_modified": read(tail.with_suffix(".json"))["modified"],
        "etag": read(tail.with_suffix(".json"))["etag"],
    }


def member_path(info):
    return RAW / f"{info['start']}-{info['length']}"


def content(info):
    raw = member_path(info).read_bytes()
    if len(raw) != info["length"] or sha(raw) != info["range_sha256"]:
        raise ValueError("Changed CSTR member bytes")
    sig, _, flags, method, _, _, _, _, _, n, extra = LOCAL.unpack_from(raw)
    start = LOCAL.size
    if (
        sig != b"PK\x03\x04" or flags & 1 or method != info["method"] or extra > 96
        or raw[start:start + n].decode("utf-8") != info["name"]
    ):
        raise ValueError("Changed local header")
    start += n + extra
    return raw[start:start + info["packed"]]


def download(client):
    inventory = read(PRIVATE / "index.json")
    if digest(PRIVATE / "index.json") != read(PROVENANCE)["index_sha256"]:
        raise ValueError("Changed pinned ZIP directory")
    archive = inventory["archive"]
    if any(digest(RAW / k) != v for k, v in inventory["metadata_sha256"].items()):
        raise ValueError("Changed CSTR metadata")
    members = inventory["members"]
    candidates = {key[:4] for key in members if key != "speakers"}
    paired = {sp for sp in candidates if sum(k.startswith(sp + "_") for k in members) == 4}
    inventory["members"] = {k: v for k, v in members.items() if k == "speakers" or k[:4] in paired}
    for i, entry in enumerate(sorted(inventory["members"].values(), key=lambda x: x["start"])):
        path = client.fetch(archive, entry["start"], entry["length"])
        receipt = read(path.with_suffix(".json"))
        if receipt["etag"] != inventory["etag"] or receipt["modified"] != inventory["last_modified"]:
            raise ValueError("Archive version changed during collection")
        entry["range_sha256"] = receipt["sha256"]
        if i % 50 == 0:
            print("staged", i + 1, "reserved_bytes", client.reserved, flush=True)
    freeze(STAGE, inventory | {"reserved_bytes": client.reserved, "source": digest(PROVENANCE)})
    freeze(RANGES, {
        "source": digest(PROVENANCE), "protocol": digest(PLAN), "staging_sha256": digest(STAGE),
        "reserved_bytes": client.reserved, "payload_limit": SOURCE["payload_limit"],
        "complete_pairs": len(paired), "incomplete_pairs_omitted": len(candidates - paired),
        "fetched_members": len(inventory["members"]),
        "receipts": {
            path.stem: read(path)["sha256"] for path in sorted(RAW.glob("*.json"))
        },
    })
    print("sealed", digest(STAGE), "reserved_bytes", client.reserved)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("metadata", "index", "download"))
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    os.umask(0o077)
    allowed()
    PRIVATE.mkdir(exist_ok=True, parents=True)
    with (PRIVATE / "collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = CSTR()
        try:
            if args.action == "metadata":
                print(client.description())
            elif args.action == "index":
                data = index(client)
                path = PRIVATE / "index.json"
                total = sum(m["length"] for m in data["members"].values()) + client.reserved
                if total > SOURCE["payload_limit"]:
                    raise SystemExit("Insufficient CSTR budget")
                freeze(path, data)
                freeze(PROVENANCE, {
                    **{k: v for k, v in data.items() if k != "members"},
                    "index_sha256": digest(path), "selected_ranges": len(data["members"]),
                    "full_archive_verified": False, "maximum_payload": total,
                })
                print(read(PROVENANCE))
            else:
                download(client)
        finally:
            client.http.close()


if __name__ == "__main__":
    main()
