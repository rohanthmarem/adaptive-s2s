from __future__ import annotations

import argparse
import struct
from collections import Counter, defaultdict

from .common import SOURCE, WORK, Rejected, check_id, load, offline, require, seal, show


SENTINELS = {0: "zero", 0xFFFFFFFF: "ones"}


def parse_bounds(blob):
    physical = len(blob)
    require(12 <= physical <= 64 * 1024**2, "size")
    magic, length, form = struct.unpack("<4sI4s", blob[:12])
    require(magic == b"RIFF" and form == b"WAVE", "not_wave")
    end = length + 8
    riff = SENTINELS.get(length, "declared")
    mismatch = "none"
    pos = 12
    fmt = None
    for _ in range(128):
        require(pos + 8 <= physical, "missing_data")
        kind, size = struct.unpack("<4sI", blob[pos:pos + 8])
        pos += 8
        extent = pos + size
        if mismatch == "none" and riff == "declared" and extent > end:
            mismatch = {b"fmt ": "format", b"data": "data"}.get(kind, "other")
        if kind == b"data":
            require(fmt is not None, "missing_format")
            tag, channels, rate, byte_rate, stride, bits = fmt
            require(0 < channels <= 64 and 0 < rate <= 768000 and 0 < bits <= 64 and stride > 0, "bad_format")
            data = SENTINELS.get(size, "declared")
            return {
                "format": (tag, channels, rate, bits, stride),
                "format_valid": rate * stride == byte_rate and channels * ((bits + 7) // 8) == stride,
                "riff": riff,
                "data": data,
                "first_mismatch": mismatch,
                "physical_minus_riff": physical - end if riff == "declared" else None,
                "physical_minus_data": physical - extent if data == "declared" else None,
                "riff_minus_data": end - extent if riff == data == "declared" else None,
                "physical_body": physical - pos,
                "declared_body": size if data == "declared" else None,
                "header_bytes": pos,
            }
        require(extent <= physical, "non_data_overrun")
        if kind == b"fmt ":
            require(fmt is None and size >= 16, "invalid_format")
            fmt = struct.unpack("<HHIIHH", blob[pos:pos + 16])
        pos = extent + size % 2
    raise Rejected("header_limit")


def distribution(counter):
    values = [value for value, count in counter.most_common(6) if count > 1]
    return {
        "total": sum(counter.values()),
        "min": min(counter, default=0),
        "max": max(counter, default=0),
        "negative": sum(n for value, n in counter.items() if value < 0),
        "equal": counter[0],
        "positive": sum(n for value, n in counter.items() if value > 0),
        "repeated": {str(v): counter[v] for v in values},
    }


class Summary:
    def __init__(self):
        self.counts = Counter()
        self.layouts = defaultdict(Counter)
        self.differences = defaultdict(Counter)

    def add(self, blob):
        if blob is None:
            self.counts["null"] += 1
            return
        try:
            result = parse_bounds(blob)
        except Rejected as error:
            self.counts[str(error)] += 1
            return
        name = "_".join(map(str, result["format"]))
        stride = result["format"][-1]
        values = self.layouts[name]
        self.counts["read"] += 1
        values["clips"] += 1
        values["format_valid"] += int(result["format_valid"])
        values["riff_" + result["riff"]] += 1
        values["data_" + result["data"]] += 1
        values["first_" + result["first_mismatch"]] += 1
        values["physical_aligned"] += int(result["physical_body"] % stride == 0)
        if result["physical_body"] % stride == 0:
            values["physical_frames_to_eof"] += result["physical_body"] // stride
        for field in ("physical_minus_riff", "physical_minus_data", "riff_minus_data", "header_bytes"):
            if result[field] is not None:
                self.differences[field][result[field]] += 1
        declared = result["declared_body"]
        if declared is not None:
            fitting = declared <= result["physical_body"]
            aligned = declared % stride == 0
            values["fits"] += int(fitting)
            values["exact_end"] += int(declared == result["physical_body"])
            values["declared_aligned"] += int(aligned)
            values["complete"] += int(fitting and aligned and result["format_valid"])
            values["trailing_unknown"] += int(result["physical_body"] > declared + declared % 2)
            if fitting and aligned and result["format_valid"]:
                values["complete_frames"] += declared // stride

    def report(self):
        return {"counts": dict(self.counts), "layouts": {k: dict(v) for k, v in self.layouts.items()},
                "differences": {k: distribution(v) for k, v in self.differences.items()}}


def inspect(archive, summary, index):
    from .archive import batches, fields, selected_groups, turns

    columns = turns(fields(summary), "user", "audio")
    counts = Summary()
    for group, offsets in selected_groups(index).items():
        for column in columns:
            for i, batch in batches(archive, group, [column + ".bytes"]):
                if i not in offsets:
                    continue
                row = batch[column][0]
                require([f.name for f in row.type] == ["bytes"], "unrequested_projection")
                if not row.is_valid or not row["bytes"].is_valid:
                    counts.add(None)
                else:
                    counts.add(memoryview(row["bytes"].as_buffer()))
    require(sum(counts.counts.values()) == len(index) * len(columns), "slot_coverage")
    return {"tasks": len(index), "slots": len(index) * len(columns), **counts.report()}


def main():
    from .archive import INDEX, verified_archive
    from .transfer import ARCHIVE, SOURCE_LOCK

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
    key = seal(WORK / "riff.json", "bounds", {"index": args.index_pin, **result})
    show({"pin": key, **result})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        show({"rejected": str(error) if isinstance(error, Rejected) else type(error).__name__})
        raise SystemExit(1) from None
