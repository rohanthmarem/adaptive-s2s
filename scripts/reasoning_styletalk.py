from __future__ import annotations

import csv
import io
import os
import re
import stat
import unicodedata
from collections import Counter
from itertools import combinations
from pathlib import Path

from scripts.reasoning_direct_store import ROOT, require, sha

DESIGN = ROOT / "experiments/reasoning/styletalk/design.json"
SOURCE = ROOT / "out/encoder_v6/styletalk"
WORK = ROOT / "out/reasoning/styletalk/schema"
MAX_BYTES = 2**21
HEAD = re.compile(r"[A-Za-z0-9_ .()/-]{0,64}")
STYLE = re.compile(
    r"(?:neutral|cheerful|sad|friendly|unfriendly|slow|medium|fast|quiet|loud)", re.I
)
SOUND = re.compile(r"\.(?:wav|mp3|flac|ogg|m4a)$", re.I)


def read_pinned(path: Path, limit: int, expected: str) -> bytes:
    require(path.resolve(strict=True) == path, "source_symlink")
    with open(path, "rb", opener=safe_open) as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit, "source_size")
        data = source.read(info.st_size)
    require(len(data) == info.st_size and sha(data) == expected, "source_pin")
    return data


def safe_open(name, flags):
    return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)


def canonical(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def table(data):
    text = data.decode("utf-8-sig")
    require("\0" not in text, "csv_nul")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    names = next(reader, [])
    require(1 <= len(names) <= 48, "csv_width")
    require(all(HEAD.fullmatch(key) for key in names), "csv_header")
    require(len(set(names)) == len(names), "duplicate_header")
    rows = []
    for row in reader:
        require(len(row) == len(names), "row_width")
        require(len(rows) < 4096, "row_limit")
        rows.append(tuple(map(canonical, row)))
    require(bool(rows), "empty_training")
    return names, rows


def sizes(keys):
    counts = Counter(keys)
    return {str(n): sum(k == n for k in counts.values()) for n in (1, 2, 3)} | {
        "4+": sum(k > 3 for k in counts.values())
    }


def shape(cell):
    if not cell:
        return "empty"
    if SOUND.search(cell):
        return "audio_path"
    if cell.isdecimal():
        return "integer"
    if STYLE.fullmatch(cell):
        return "style"
    if cell in ("A", "B"):
        return "role"
    if cell[0] in "[({<" and cell[-1] in "])}>":
        return "structured"
    if re.match(r"^[AB]\s*\([^)]+\)\s*:", cell):
        return "tagged_turn"
    return "other"


def column_stats(cells):
    return {
        "distinct": len(set(cells)),
        "empty": cells.count(""),
        "max_chars": max(map(len, cells)),
        "types": dict(Counter(map(shape, cells))),
        "simple_styles": sorted({x.lower() for x in cells if STYLE.fullmatch(x)}),
        "unique_without_case": len({x.casefold() for x in cells}),
        "multiplicity": sizes(cells),
    }


def inspect_schema(data, population):
    fields, rows = table(data)
    columns = list(zip(*rows))
    profiles = {key: column_stats(values) for key, values in zip(fields, columns)}
    expected = population["sizes"] | {"4+": 0}
    single = [key for key, profile in profiles.items() if profile["multiplicity"] == expected]
    pairs = []
    for i, j in combinations(range(len(fields)), 2):
        if any(profiles[fields[k]]["distinct"] >= population["contexts"] for k in (i, j)):
            continue
        if sizes(zip(columns[i], columns[j])) == expected:
            pairs.append([fields[i], fields[j]])
    return {
        "rows": len(rows),
        "matches_sample_count": len(rows) == population["samples"],
        "matches_context_count": len(rows) == population["contexts"],
        "fields": profiles,
        "single_key_matches": single,
        "two_key_matches": pairs,
        "role_binding": "pending",
    }


def train_schema(config, source=SOURCE):
    metadata = config["source"]["metadata"]
    require(set(metadata) == {"LICENSE", "train.csv"}, "allowlist")
    limit = min(MAX_BYTES, config["schema"]["max_input_bytes"])
    license_text = read_pinned(source / "LICENSE", limit, metadata["LICENSE"])
    require(license_text.startswith(b"MIT License"), "license")
    require(config["source"]["notice"].encode() in license_text, "attribution")
    data = read_pinned(source / "train.csv", limit - len(license_text), metadata["train.csv"])
    return {
        "verified": metadata,
        "bytes": {"LICENSE": len(license_text), "train.csv": len(data)},
        "profile": inspect_schema(data, config["population"]["train"]),
    }
