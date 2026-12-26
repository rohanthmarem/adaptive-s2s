from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from scripts.stress_understanding_source import (
    ROOT,
    WORK,
    atomic,
    cast,
    checked,
    contraprost,
    encode,
    sha,
    stress_test,
)

EPD = WORK / "epd"
PINS = ROOT / "experiments/reasoning/stress_epd_sources.json"
FILES = ("manifest.jsonl", "neutral.jsonl", "private/options.jsonl", "private/answers.jsonl")
ITEMS = set(range(1, 51)) - {3, 4, 45}


def fetch(folder, pins):
    for name, desc in pins["files"].items():
        dest = folder / name
        if dest.exists():
            continue
        if (
            not re.fullmatch(r"https://osf\.io/download/[a-z0-9]+/", desc["url"])
            or not 0 < desc["bytes"] < 30_000_000
        ):
            raise ValueError("Unexpected public release")
        tmp = dest.with_suffix(".part")
        size = 0
        digest = hashlib.sha256()
        with urllib.request.urlopen(desc["url"], timeout=15) as response, tmp.open("wb") as out:
            while chunk := response.read(262144):
                size += len(chunk)
                if size > desc["bytes"]:
                    raise ValueError("Source size limit")
                digest.update(chunk)
                out.write(chunk)
        if (size, digest.hexdigest()) != (desc["bytes"], desc["sha256"]):
            raise ValueError("Unexpected OSF revision")
        tmp.replace(dest)


def read_table(lines):
    rows = {}
    for line in lines:
        fields = re.split(r" {2,}", line.strip())
        if len(fields) == 6 and fields[0].isdigit():
            index = int(fields[0])
            if index in rows or line.startswith(" "):
                raise ValueError("Ambiguous first row")
            rows[index] = [fields[1:]]
        elif len(fields) == 5 and line.startswith(" ") and rows:
            rows[index].append(fields)
    if set(rows) != ITEMS or any(len(v) != 2 for v in rows.values()):
        raise ValueError("Expected two five-column rows per contrast")
    return rows


def canonical(parts):
    return " ".join(parts).casefold().replace("’", "'")


def contrast(rows):
    a, b = rows
    if any(canonical([x]) != canonical([y]) for x, y in zip(a[:3], b[:3], strict=True)):
        return None
    text = canonical(a[:3])
    options = [canonical(row[3:]) for row in rows]
    if not all(re.fullmatch(r"[a-z]+(?:'[a-z]*)?", w) for w in text.split()) or len(set(options)) != 2:
        raise ValueError("Malformed contrast")
    start = len(a[0].split())
    middle = start + len(a[1].split())
    end = len(text.split())
    if not 0 < start < middle < end:
        raise ValueError("Empty target")
    return {
        "text": text,
        "options": options,
        "positions": [list(range(start, middle)), list(range(middle, end))],
        "exact": " ".join(a[:3]).casefold() == " ".join(b[:3]).casefold(),
        "single": middle - start == end - middle == 1
        and a[1].isupper()
        and not a[2].isupper()
        and not b[1].isupper()
        and b[2].isupper(),
    }


def materials(path, digest):
    pdf = checked(path, digest)
    text = subprocess.check_output(["pdftotext", "-layout", "-", "-"], input=pdf, timeout=10).decode()
    values = {i: contrast(rows) for i, rows in read_table(text.splitlines()).items()}
    if {k for k, v in values.items() if v is None} != {9}:
        raise ValueError("Unexpected first-clause disagreements")
    return {i: v for i, v in values.items() if v is not None}


def chunk(tag, data):
    return struct.pack("<4sI", tag, len(data)) + data + (b"\0" if len(data) % 2 else b"")


def anonymous_wave(raw):
    tag, declared, kind = struct.unpack_from("<4sI4s", raw)
    if (tag, declared, kind) != (b"RIFF", len(raw) - 8, b"WAVE"):
        raise ValueError("Invalid WAVE container")
    parts = {}
    offset = 12
    while offset < len(raw):
        tag, size = struct.unpack_from("<4sI", raw, offset)
        offset += 8
        if tag in parts or offset + size > len(raw):
            raise ValueError("Malformed or duplicate chunk")
        parts[tag] = raw[offset : offset + size]
        offset += size + size % 2
    if offset != len(raw) or b"fmt " not in parts or b"data" not in parts:
        raise ValueError("Incomplete source WAV")
    fmt = parts[b"fmt "]
    code, channels, hz, rate, width, bits = struct.unpack("<HHIIHH", fmt)
    if (code, width, bits) not in {(1, 2, 16), (3, 4, 32)} or (channels, hz, rate) != (
        1,
        44100,
        44100 * width,
    ):
        raise ValueError("Unexpected focus recording format")
    payload = parts[b"data"]
    frames, remainder = divmod(len(payload), width)
    if remainder or not 4410 <= frames <= 441000 or not any(payload):
        raise ValueError("Invalid signal length or silence")
    fact = b""
    if code == 3:
        if any(not math.isfinite(x) for (x,) in struct.iter_unpack("<f", payload)):
            raise ValueError("Non-finite float recording")
        fact = chunk(b"fact", struct.pack("<I", frames))
    clean = chunk(b"RIFF", b"WAVE" + chunk(b"fmt ", fmt) + fact + chunk(b"data", payload))
    return clean, sha(payload), frames, bits


def recording(name, actor):
    path = Path(name)
    if path.parent.as_posix() != actor + "focus":
        raise ValueError("Wrong speaker folder")
    if actor == "M04":
        if path.name == "focus26_eary.wav":
            return 26, None
        match = re.fullmatch(r"focus([0-9]{1,2})_(early|late)\.wav", path.name)
        sides = ("early", "late")
    else:
        match = re.fullmatch(actor + r"_focus([0-9]{2})_(word1|word2)\.wav", path.name)
        sides = ("word1", "word2")
    if not match:
        raise ValueError("Unknown recording key")
    return int(match[1]), sides.index(match[2])


def clips(source, pins):
    signals = set()
    for name, desc in sorted(pins["files"].items()):
        if not name.endswith(".zip"):
            continue
        path = source / name
        with path.open("rb") as f:
            if (
                path.stat().st_size != desc["bytes"]
                or hashlib.file_digest(f, "sha256").hexdigest() != desc["sha256"]
            ):
                raise ValueError("Unrecognized archive")
        actor = name[:3]
        seen = set()
        with zipfile.ZipFile(path) as packed:
            for entry in packed.infolist():
                if (
                    entry.is_dir()
                    or entry.filename.startswith("__MACOSX/")
                    or Path(entry.filename).name.startswith(".")
                ):
                    continue
                if not 44 < entry.file_size <= 2_000_000:
                    raise ValueError("Oversized member")
                index, side = recording(entry.filename, actor)
                clean, signal, frames, bits = anonymous_wave(packed.read(entry))
                if signal in signals or (index, side) in seen:
                    raise ValueError("Duplicate speech or annotation")
                signals.add(signal)
                seen.add((index, side))
                if actor == "M04" and index == 26:
                    continue
                yield actor, index, side, clean, frames, bits
        expected = {(i, s) for i in ITEMS for s in (0, 1)}
        if actor == "M04":
            expected.remove((26, 0))
            expected.add((26, None))
        if seen != expected:
            raise ValueError("Unpaired archive")
    if len(signals) != 564:
        raise ValueError("Missing source recordings")


def letters(text):
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def audit(held, pins):
    internal = {k: json.loads(checked(ROOT / k, digest)) for k, digest in pins["internal"].items()}
    expresso = internal["out/encoder_v6/expresso/sources.json"]
    alignment = internal["out/encoder_v6/alignment/clips.json"]["rows"]
    meetings = {r["meeting"]: r for r in internal["data/conversation/ami_scenario/manifest.json"]}
    texts = {letters(v["text"]) for v in held.values()}
    if len(texts) != 46:
        raise ValueError("Expected unique normalized held-out clauses")
    corpora = defaultdict(list)
    actors = defaultdict(set)
    for row in alignment:
        name = "timing_" + row["kind"] + "_" + row["split"]
        corpora[name].append(" ".join(row["words"]))
        if row["kind"] == "ami":
            meeting = meetings[row["meeting"]]
            if meeting["split"] != row["split"] or meeting["team"] != row["team"]:
                raise ValueError("Invalid training identity")
            actors[name].update(meeting["speakers"].values())
        else:
            actors[name].add(row["team"])
    for row in expresso:
        name = "focus_" + row["split"]
        corpora[name].append(row["text"])
        actors[name].add(row["speaker_id"])
    for name, dataset in (("StressTest", stress_test), ("Apple", contraprost), ("CAST", cast)):
        corpora[name] = [q.text for q in dataset()]
    speaker_keys = {name[:3].casefold() for name in pins["files"] if name.endswith(".zip")}
    summary = {}
    for name, rows in sorted(corpora.items()):
        keys = {letters(x) for x in rows}
        speaker_ids = {x.casefold() for x in actors[name]}
        overlap = len(texts & keys)
        collisions = len(speaker_ids & speaker_keys)
        embedded = sum(any(clause in item for item in keys) for clause in texts)
        if overlap or collisions:
            raise ValueError("Corpus overlap in " + name)
        summary[name] = {
            "rows": len(rows),
            "prompts": len(keys),
            "overlap": overlap,
            "substring_overlap": embedded,
            "actor_ids": len(speaker_ids),
            "actor_id_collisions": collisions if speaker_ids else None,
        }
    return summary


def make_rows(path, actor, side, entry, digest):
    key = digest[:24]
    text = entry["text"]
    options = sorted(entry["options"], key=lambda s: sha(encode([text, s])))
    answer = options.index(entry["options"][side])
    return (
        {"id": key, "sha256": digest, "path": str(path.relative_to(ROOT))},
        {"id": key, "text": text},
        {"id": key, "options": options},
        {
            "id": key,
            "actor": actor,
            "label": answer,
            "positions": entry["positions"][side],
            "exact": entry["exact"],
            "single": entry["single"],
        },
    )


def write_or_verify(path, data, build):
    if build and not path.exists():
        atomic(path, data)
    elif path.read_bytes() != data:
        raise ValueError("Artifact drift in " + path.name)


def assemble(*, download=False, build=False):
    pins = json.loads(PINS.read_bytes())
    source = EPD / "private"
    if download:
        source.mkdir(parents=True, exist_ok=True)
        fetch(source, pins)
    if build:
        (EPD / "audio").mkdir(parents=True, exist_ok=True)
    held = materials(source / "focus.pdf", pins["files"]["focus.pdf"]["sha256"])
    overlap = audit(held, pins)
    rows = {}
    counts = Counter()
    duration = 0
    nbytes = 0
    for actor, index, side, clean, frames, bits in clips(source, pins):
        if index not in held:
            continue
        digest = sha(clean)
        key = digest[:24]
        if key in rows:
            raise ValueError("Repeated anonymous ID")
        path = EPD / "audio" / (key + ".wav")
        write_or_verify(path, clean, build)
        rows[key] = make_rows(path, actor, side, held[index], digest)
        counts[bits] += 1
        duration += frames
        nbytes += len(clean)
    if len(rows) != 550:
        raise ValueError("Wrong retained count")
    digests = {}
    for name, table in zip(FILES, zip(*(rows[k] for k in sorted(rows)), strict=True), strict=True):
        data = encode(table)
        write_or_verify(EPD / name, data, build)
        digests[name] = sha(data)
    summary = {
        "records": len(rows),
        "pairs": len(rows) // 2,
        "items": len(held),
        "speakers": 6,
        "sample_rate": 44100,
        "exact_pairs": sum(r[3]["exact"] for r in rows.values()) // 2,
        "single_target_pairs": sum(r[3]["single"] for r in rows.values()) // 2,
        "formats": dict(counts),
        "seconds": round(duration / 44100, 4),
        "bytes": nbytes,
        "release": sha(PINS.read_bytes()),
        "fingerprints": digests,
        "audit": overlap,
    }
    write_or_verify(
        EPD / "integrity.json", (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode(), build
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    print(json.dumps(assemble(download=args.fetch, build=args.build), indent=2))
