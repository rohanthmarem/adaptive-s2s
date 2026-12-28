from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict

from reasoning_direct_store import ROOT, read, require, save, save_bytes, sha, timestamp

STORE = ROOT / "out/reasoning/coverage"
BUDGET = 512 * 2**20
FILE = re.compile(r"sqa5/validation-(\d{5})-of-(\d{5})\.parquet")
COLUMNS = {
    "metadata": ("question_id", "question_speaker_id", "raw_question_text"),
    "audio": ("question_audio.bytes",),
    "answers": ("answer_spans.answer",),
}


def checked_url(url):
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    require(
        parts.scheme == "https" and (host == "huggingface.co" or host.endswith((".hf.co", ".huggingface.co")))
        and parts.port in (None, 443) and parts.username is None and parts.password is None,
        "Unexpected distribution host",
    )
    return url


class PublicRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, checked_url(newurl))


def validate_response(response, span):
    require(response.headers.get("Content-Encoding", "identity") == "identity", "Encoded representation")
    if span is None:
        require(response.status == 200, "Partial file")
        return
    offset, size, total = span
    expected = f"bytes {offset}-{offset + size - 1}/{total}"
    require(response.status == 206 and response.headers.get("Content-Range") == expected, "Non-exact range")
    require(int(response.headers.get("Content-Length", size)) == size, "Changed range length")


def request(url, limit, span=None):
    headers = {"Accept-Encoding": "identity"}
    if span is not None:
        start, size, total = span
        require(0 <= start and start + size <= total and 0 < size == limit < total, "Invalid extent")
        headers["Range"] = f"bytes={start}-{start + size - 1}"
    req = urllib.request.Request(checked_url(url), headers=headers)
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}), PublicRedirect())
    try:
        with http.open(req, timeout=12) as response:
            validate_response(response, span)
            data = response.read(limit + 1)
            require(0 < len(data) <= limit and (not span or len(data) == limit), "Incomplete or oversized response")
            return data
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Public download failed, HTTP {exc.code}") from None
    except OSError as exc:
        raise RuntimeError(f"Public transport failure {type(exc).__name__}") from None


def endpoint(spec, file, model=False):
    prefix = "" if model else "datasets/"
    return f"https://huggingface.co/{prefix}{spec['repo']}/resolve/{spec['revision']}/{file}"


def info(spec, model=False):
    kind = "models" if model else "datasets"
    url = f"https://huggingface.co/api/{kind}/{spec['repo']}/revision/{spec['revision']}?blobs=true"
    record = json.loads(request(url, 2**21))
    require(record["sha"] == spec["revision"] and record["id"] == spec["repo"], "Changed upstream revision")
    return record["siblings"]


def vocabulary(spec, path):
    files = [item for item in info(spec, True) if item["rfilename"] == "vocab.txt"]
    require(len(files) == 1 and 0 < files[0]["size"] < 2**20, "Unexpected vocabulary metadata")
    item = files[0]
    data = path.read_bytes() if path.exists() else request(endpoint(spec, "vocab.txt", True), item["size"])
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    valid = item["lfs"]["sha256"] == sha(data) if item.get("lfs") else item["blobId"] == blob
    require(len(data) == item["size"] and valid, "Changed WordPiece vocabulary")
    save_bytes(path, data)
    return {"bytes": len(data), "blob": blob, "sha256": sha(data)}


def validation_files(items):
    selected = sorted((item for item in items if FILE.fullmatch(item["rfilename"])), key=lambda x: x["rfilename"])
    require(0 < len(selected) < 100, "No isolated validation shards")
    result = []
    for i, item in enumerate(selected):
        name = item["rfilename"]
        require(name == f"sqa5/validation-{i:05d}-of-{len(selected):05d}.parquet", "Noncontiguous validation shards")
        require(item["size"] == item["lfs"]["size"] and item["size"] > 12, "Unknown validation size")
        result.append({"path": name, "size": item["size"], "lfs": item["lfs"]["sha256"]})
    return result


def append(path, row):
    with path.open("a") as stream:
        print(json.dumps(row, sort_keys=True), file=stream)
        stream.flush()
        os.fsync(stream.fileno())


class Ranges:
    def __init__(self, spec, root=STORE):
        self.spec = spec
        self.log = root / "budget.jsonl"
        self.records = root / "ranges.jsonl"
        prior = self.log.read_text().splitlines() if self.log.exists() else ()
        self.used = sum(json.loads(line)["bytes"] for line in prior)

    def fetch(self, item, start, length, purpose):
        require(FILE.fullmatch(item["path"]) and purpose in {"header", "footer", *COLUMNS}, "Forbidden source")
        require(0 < length <= BUDGET - self.used, "Cumulative validation range limit")
        row = {"file": item["path"], "start": start, "bytes": length, "purpose": purpose, "utc": timestamp()}
        append(self.log, row)
        self.used += length
        data = request(endpoint(self.spec, item["path"]), length, (start, length, item["size"]))
        append(self.records, row | {"sha256": sha(data)})
        return data


class View(io.RawIOBase):
    def __init__(self, size, chunks):
        super().__init__()
        self.size = size
        self.chunks = chunks
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        require(0 <= self.position <= self.size, "Invalid seek")
        return self.position

    def read(self, size=-1):
        start = self.position
        stop = self.size if size < 0 else min(self.size, start + size)
        self.position = stop
        if start in self.chunks and stop - start == len(self.chunks[start]):
            return self.chunks[start]
        data = bytearray(stop - start)
        for offset, chunk in self.chunks.items():
            left, right = max(start, offset), min(stop, offset + len(chunk))
            if left < right:
                data[left - start:right - start] = chunk[left - offset:right - offset]
        return bytes(data)


def canonical(path):
    return re.sub(r"\.list\.(?:element|item)(?=\.|$)", "", path)


def footer(item, fetch):
    n = item["size"]
    require(fetch(item, 0, 4, "header") == b"PAR1", "Bad Parquet header")
    tail = fetch(item, n - 8, 8, "footer")
    length, magic = struct.unpack("<I4s", tail)
    require(magic == b"PAR1" and 0 < length < min(n - 12, 8 * 2**20), "Bad Parquet footer")
    offset = n - 8 - length
    return offset, fetch(item, offset, length, "footer") + tail


def layout(group, end):
    columns = {}
    spans = []
    for i in range(group.num_columns):
        column = group.column(i)
        start = column.dictionary_page_offset if column.has_dictionary_page else column.data_page_offset
        length = column.total_compressed_size
        require(not column.file_path and 4 <= start < start + length <= end, "Invalid column extent")
        spans.append((start, start + length))
        name = canonical(column.path_in_schema)
        require(name not in columns, "Ambiguous column")
        columns[name] = (i, start, length)
    spans.sort()
    require(all(left[1] <= right[0] for left, right in zip(spans, spans[1:])), "Overlapping columns")
    return columns


def projection(item, fetch, purpose, picks=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    require((purpose == "metadata") == (picks is None) and purpose in COLUMNS, "Missing row projection")
    if picks is not None:
        require(0 < len(picks) <= 18 and len(set(picks)) == len(picks), "Unauthorized row count")
    offset, data = footer(item, fetch)
    if picks is not None:
        require(item["footer_sha256"] == sha(data), "Changed shard metadata")
    chunks = {0: b"PAR1", offset: data}
    stream = View(item["size"], chunks)
    source = pq.ParquetFile(stream, pre_buffer=False, buffer_size=0)
    count = source.metadata.num_rows
    if picks is not None:
        require(count == item["rows"] and min(picks) >= 0 and max(picks) < count, "Invalid selected row")
    result = {}
    base = 0
    for i in range(source.num_row_groups):
        group = source.metadata.row_group(i)
        limit = base + group.num_rows
        rows = list(range(base, limit)) if picks is None else [j for j in picks if base <= j < limit]
        if rows:
            columns = layout(group, offset)
            indices = []
            for name in COLUMNS[purpose]:
                index, start, size = columns[name]
                chunks[start] = fetch(item, start, size, purpose)
                indices.append(index)
            table = source.reader.read_row_group(i, column_indices=indices, use_threads=False)
            projected = table.take(pa.array([j - base for j in rows], type=pa.int64()))
            result.update(zip(rows, projected.to_pylist(), strict=True))
            del projected, table
            for name in COLUMNS[purpose]:
                del chunks[columns[name][1]]
        base = limit
    require(base == count and len(result) == (count if picks is None else len(picks)), "Incomplete projection")
    return item | {"rows": count, "footer_sha256": sha(data)}, result


def metadata(spec):
    ranges = Ranges(spec)
    files = []
    rows = []
    for shard, item in enumerate(validation_files(info(spec))):
        full, records = projection(item, ranges.fetch, "metadata")
        files.append(full)
        rows.extend(row | {"shard": shard, "row": position} for position, row in records.items())
        print("metadata", len(files), len(rows), ranges.used, flush=True)
    save(STORE / "shards.json", files)
    return rows


def selected_rows(spec, selected, purpose, skip=()):
    require(purpose in ("audio", "answers") and len(selected) == 18, "Coverage projection only")
    require(not skip or purpose == "audio" and set(skip) <= {r["key"] for r in selected}, "Invalid resume")
    files = read(STORE / "shards.json")
    groups = defaultdict(dict)
    ranges = Ranges(spec)
    for row in selected:
        groups[row["shard"]][row["row"]] = row["key"]
    require(sum(map(len, groups.values())) == 18, "Duplicate selection")
    for shard, positions in sorted(groups.items()):
        positions = {i: key for i, key in positions.items() if key not in skip}
        if not positions:
            continue
        _, records = projection(files[shard], ranges.fetch, purpose, sorted(positions))
        for index, record in records.items():
            yield positions[index], record
        print(purpose, "shard", shard, "budget", ranges.used, flush=True)
