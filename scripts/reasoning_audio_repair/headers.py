from __future__ import annotations

import argparse
import struct
from collections import Counter

from .archive import INDEX, batches, fields, selected_groups, turns, verified_archive
from .common import SOURCE, WORK, Rejected, check_id, load, offline, require, seal, show
from .transfer import ARCHIVE, SOURCE_LOCK


def layout(data):
    require(12 <= len(data) <= 64 * 1024**2, "size")
    magic, length, form = struct.unpack_from("<4sI4s", data)
    if magic != b"RIFF" or form != b"WAVE":
        formats = {b"fLaC": "flac", b"OggS": "ogg", b"FORM": "aiff", b"RF64": "rf_wave",
                   b"caff": "caf", b"\x1aE\xdf\xa3": "ebml"}
        if magic.startswith(b"ID3"):
            raise Rejected("id_tag")
        if length == int.from_bytes(b"ftyp", "little"):
            raise Rejected("iso_media")
        raise Rejected(formats.get(magic, "other_container"))
    end = 8 + length
    require(end <= len(data), "truncated")
    pos = 12
    fmt = None
    for _ in range(128):
        require(pos + 8 <= end, "missing_data")
        chunk, size = struct.unpack_from("<4sI", data, pos)
        pos += 8
        require(pos + size <= end, "malformed_chunk")
        if chunk == b"fmt ":
            require(fmt is None and size >= 16, "invalid_format")
            fmt = struct.unpack_from("<HHIIHH", data, pos)
        elif chunk == b"data":
            require(fmt is not None and size > 0, "invalid_data")
            tag, channels, rate, byte_rate, stride, bits = fmt
            require(0 < channels <= 64 and 0 < rate <= 768000 and 0 < bits <= 64 and stride > 0, "bad_layout")
            require(size % stride == 0 and rate * stride == byte_rate, "misaligned")
            return (tag, channels, rate, bits, stride), size // stride
        pos += size + size % 2
    raise Rejected("header_limit")


def inspect(archive, summary, index):
    columns = turns(fields(summary), "user", "audio")
    counts, frames, failures = Counter(), Counter(), Counter()
    nulls = 0
    for group, offsets in selected_groups(index).items():
        for column in columns:
            for i, batch in batches(archive, group, [column + ".bytes"]):
                if i not in offsets:
                    continue
                row = batch[column][0]
                require([f.name for f in row.type] == ["bytes"], "unrequested_projection")
                if not row.is_valid or not row["bytes"].is_valid:
                    nulls += 1
                    continue
                try:
                    key, length = layout(row["bytes"].as_buffer())
                except Rejected as error:
                    failures[str(error)] += 1
                    continue
                counts[key] += 1
                frames[key] += length
    require(nulls + sum(counts.values()) + sum(failures.values()) == len(index) * len(columns), "header_coverage")
    return {
        "tasks": len(index),
        "nulls": nulls,
        "failures": dict(failures),
        "layouts": [
            {"format": k[0], "channels": k[1], "rate": k[2], "bits": k[3], "stride": k[4],
             "clips": counts[k], "frames": frames[k], "duration_ms": frames[k] * 1000 // k[2]}
            for k in sorted(counts)
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--footer-pin", required=True)
    parser.add_argument("--source-pin", required=True)
    parser.add_argument("--index-pin", required=True)
    args = parser.parse_args()
    offline()
    summary = load(WORK / "footer.json", "footer", check_id(args.footer_pin))
    source = load(SOURCE_LOCK, "source", check_id(args.source_pin))
    index = load(INDEX, "index", check_id(args.index_pin))
    require(source["bytes"] == SOURCE["bytes"] and source["sha256"] == SOURCE["sha256"]
            and source["footer"] == args.footer_pin == index["footer"] and index["source"] == args.source_pin
            and len(index["rows"]) == SOURCE["target_rows"], "binding")
    with verified_archive(ARCHIVE, summary) as archive:
        result = inspect(archive, summary, index["rows"])
    key = seal(WORK / "headers.json", "layout", {"index": args.index_pin, **result})
    show({"pin": key, **result})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        show({"rejected": str(error) if isinstance(error, Rejected) else type(error).__name__})
        raise SystemExit(1) from None
