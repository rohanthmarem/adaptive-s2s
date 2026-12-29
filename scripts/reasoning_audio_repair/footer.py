from __future__ import annotations

import argparse
import io
import re
import struct
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .common import SOURCE, WORK, Rejected, offline, require, seal, sha, show


SIZE = SOURCE["bytes"]
LIMIT = SOURCE["footer_limit_bytes"]
URL = f"https://huggingface.co/datasets/{SOURCE['repository']}/resolve/{SOURCE['revision']}/{SOURCE['path']}"


def allowed(url):
    info = urlsplit(url)
    return (info.scheme == "https" and info.username is None and info.password is None
            and info.port in (None, 443) and info.hostname in {
                "huggingface.co", "cas-bridge.xethub.hf.co", "cdn-lfs.hf.co", "cdn-lfs.huggingface.co",
                "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co", "us.aws.cdn.hf.co", "us.gcp.cdn.hf.co"
            })


class Redirects(HTTPRedirectHandler):
    max_redirections = 4

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require(allowed(newurl), "redirect_destination")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def interval(opener, first, last, size=SIZE):
    count = last - first + 1
    require(0 <= first <= last < size and count <= LIMIT, "range_limit")
    request = Request(URL, headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"})
    with opener.open(request, timeout=7) as answer:
        require(answer.status == 206, "range_unsupported")
        require(allowed(answer.geturl()), "unexpected_origin")
        headers = answer.headers
        require(headers.get("Content-Range") == f"bytes {first}-{last}/{size}", "range_mismatch")
        require(headers.get("Content-Encoding", "identity") == "identity", "encoded_range")
        require(headers.get("Content-Length") in (None, str(count)), "range_size")
        data = answer.read(count + 1)
        require(len(data) == count, "range_short_or_excess")
        return data


def fetch(opener, size=SIZE):
    tail = interval(opener, size - 8, size - 1, size)
    length, magic = struct.unpack("<I4s", tail)
    require(magic == b"PAR1" and 0 < length <= min(size - 12, LIMIT), "invalid_footer")
    return interval(opener, size - 8 - length, size - 9, size) + tail


def parquet_options():
    return dict(memory_map=False, pre_buffer=False, buffer_size=65536, thrift_string_size_limit=LIMIT,
                thrift_container_size_limit=65536)


def summarize(meta, footer, size=SIZE, rows=SOURCE["rows"]):
    require(meta.num_rows == rows and 0 < meta.num_row_groups <= rows, "row_count")
    require(0 < meta.num_columns <= 128 and meta.serialized_size == len(footer) - 8, "metadata_shape")
    groups, columns = [], {}
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        require(group.num_columns == meta.num_columns and 0 < group.num_rows <= rows, "empty_group")
        chunks = []
        for j in range(group.num_columns):
            column = group.column(j)
            name = column.path_in_schema
            require(re.fullmatch(r"[a-zA-Z_0-9.]{1,96}", name) and not column.file_path, "foreign_column")
            start = column.dictionary_page_offset if column.has_dictionary_page else column.data_page_offset
            compressed, raw = column.total_compressed_size, column.total_uncompressed_size
            require(4 <= start <= column.data_page_offset < start + compressed <= size - len(footer),
                    "column_outside_file")
            require(0 < raw <= 8 * size, "unbounded_column")
            entry = columns.setdefault(name, {"index": j, "type": column.physical_type, "compressed": 0,
                                              "max_compressed": 0, "max_uncompressed": 0,
                                              "max_dictionary_span": 0})
            require(entry["index"] == j and entry["type"] == column.physical_type, "inconsistent_schema")
            entry["compressed"] += compressed
            entry["max_compressed"] = max(entry["max_compressed"], compressed)
            entry["max_uncompressed"] = max(entry["max_uncompressed"], raw)
            entry["max_dictionary_span"] = max(entry["max_dictionary_span"], column.data_page_offset - start)
            chunks.append([start, compressed, raw])
        groups.append({"rows": group.num_rows, "chunks": chunks})
    spans = sorted((start, start + count) for g in groups for start, count, _ in g["chunks"])
    require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "overlap")
    require(sum(g["rows"] for g in groups) == rows, "row_group_offsets")
    return {"footer_sha256": sha(footer), "footer_bytes": len(footer), "columns": columns,
            "groups": groups, "verified_full_file": False, "rows_read": 0}


def inspect(footer):
    import pyarrow.parquet as pq

    with pq.ParquetFile(io.BytesIO(b"PAR1" + footer), **parquet_options()) as handle:
        return summarize(handle.metadata, footer)


def projection(summary, names, group_ids):
    selected = sorted(set(group_ids))
    indices = [v["index"] for k, v in summary["columns"].items() if k.split(".")[0] in names]
    require(indices and selected, "empty_projection")
    chunks = [summary["groups"][i]["chunks"][j] for i in selected for j in indices]
    return {"bytes": sum(c for _, c, _ in chunks), "max_single_column_raw": max(r for _, _, r in chunks),
            "groups": len(selected), "selected_rows_upper": sum(summary["groups"][i]["rows"] for i in selected)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true", required=True)
    parser.parse_args()
    offline()
    try:
        footer = fetch(build_opener(ProxyHandler({}), Redirects()))
        result = inspect(footer)
        key = seal(WORK / "footer.json", "footer", result)
        show({"pin": key, "footer_bytes": len(footer), "groups": len(result["groups"]),
              "columns": list(result["columns"]), "max_raw": max(
                  v["max_uncompressed"] for v in result["columns"].values()), "rows_read": 0})
    except Exception as error:
        show({"rejected": str(error) if isinstance(error, Rejected) else type(error).__name__})
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
