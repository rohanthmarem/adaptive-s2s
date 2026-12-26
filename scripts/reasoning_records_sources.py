from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from hashlib import sha256
from urllib.request import urlopen
from zipfile import ZipFile

from benchmark_reasoning import EXPERIMENT

PROTOCOL = EXPERIMENT / "records_protocol.json"
SPEC = json.loads(PROTOCOL.read_text())
SOURCES = SPEC["collections"]
Cell = tuple[int, int]
_MISSING = {"", "-", "n/a", "unknown", "none", "null", "not available"}
_COORDS = re.compile(r"\((\d+),\s*(\d+)\)")


@dataclass(frozen=True)
class Question:
    text: str
    targets: tuple[Cell, ...] | None
    label: str
    position: int


@dataclass(frozen=True)
class Session:
    group: str
    key: str
    cluster: str
    labels: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    questions: tuple[Question, ...]


def download(name):
    src = SOURCES[name]
    with urlopen(src["url"], timeout=10) as stream:
        data = stream.read(src["size"] + 1)
    if len(data) != src["size"] or sha256(data).hexdigest() != src["sha256"]:
        raise ValueError("Unexpected archive")
    return ZipFile(io.BytesIO(data))


def normalized(text):
    return " ".join(re.findall(r"[^\W\d_]+|\d+", text.casefold()))


def present(text):
    return text.strip().casefold() not in _MISSING


def kv_target(turn, next_system, columns, rows):
    requested = tuple(
        dict.fromkeys(act["slot"] for act in turn["dialogue_acts"]["binary"] if act["intent"] == "request")
    )
    if not requested:
        return None, "no_request"
    if not all(c in columns for c in requested):
        return None, "request_not_in_schema"
    if next_system is None:
        return None, "no_response"
    answer = f" {normalized(next_system['utterance'])} "
    fields = tuple(columns.index(c) for c in requested)
    matching = [
        i
        for i, row in enumerate(rows)
        if all(present(row[j]) and normalized(row[j]) and f" {normalized(row[j])} " in answer for j in fields)
    ]
    if len(matching) != 1:
        return None, "multiple_rows" if matching else "no_literal_row"
    return tuple(sorted((matching[0], col) for col in fields)), "eligible"


def dialogues(stream):
    decoder = json.JSONDecoder()
    with io.TextIOWrapper(stream, encoding="utf8") as f:
        data = ""
        while chunk := f.read(65536):
            data += chunk
            while data:
                data = data.lstrip(" \n\t\r[,")
                if not data or data.startswith("]"):
                    break
                try:
                    value, consumed = decoder.raw_decode(data)
                except json.JSONDecodeError:
                    if len(data) > 1000000:
                        raise ValueError("Oversized session") from None
                    break
                yield value
                data = data[consumed:]
        if data.strip() != "]":
            raise ValueError("Truncated sessions")


def kvret(archive, phase):
    with archive.open("data/dialogues.json") as f:
        for record in dialogues(f):
            if record["data_split"] != phase:
                continue
            domain = record["domains"][0]
            turns = record["turns"]
            tables = [t["db_results"][domain] for t in turns if t["speaker"] == "system"]
            if any(table != tables[0] for table in tables):
                raise ValueError("Dynamic hidden context")
            raw = tables[0] if tables else []
            labels = tuple(raw[0]) if raw else ()
            rows = tuple(tuple(r[k].strip() for k in labels) for r in raw)
            items = []
            for i, t in enumerate(turns):
                if t["speaker"] != "user":
                    continue
                reply = turns[i + 1] if i + 1 < len(turns) and turns[i + 1]["speaker"] == "system" else None
                coords, category = kv_target(t, reply, labels, rows)
                items.append(Question(t["utterance"], coords, category, len(items)))
            yield Session(domain, record["dialogue_id"], record["dialogue_id"], labels, rows, tuple(items))


def spreadsheet(archive, name):
    with archive.open("SQA Release 1.0/" + name) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as f:
        data = csv.reader(f)
        headers = tuple(next(data))
        rows = tuple(tuple(s.strip() for s in r) for r in data)
    if not rows or any(len(r) != len(headers) for r in rows):
        raise ValueError("Irregular table")
    return headers, rows


def sqa(archive, phase):
    file = SOURCES["sqa"]["test" if phase == "test" else "development"]
    groups = {}
    tables = {}
    with archive.open("SQA Release 1.0/" + file) as raw:
        rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf8"), delimiter="\t")
        for row in rows:
            key = (row["table_file"], row["id"], row["annotator"])
            groups.setdefault(key, []).append(row)
    for (table, session, annotator), sequence in groups.items():
        if table not in tables:
            tables[table] = spreadsheet(archive, table)
        labels, rows = tables[table]
        items = []
        for v in sorted(sequence, key=lambda x: int(x["position"])):
            cells = tuple(sorted((int(r), int(c)) for r, c in _COORDS.findall(v["answer_coordinates"])))
            valid = bool(cells) and all(r < len(rows) and c < len(labels) for r, c in cells)
            items.append(
                Question(
                    v["question"],
                    cells if valid else None,
                    "eligible" if valid else "invalid",
                    int(v["position"]),
                )
            )
        yield Session("sqa", f"{session}/{annotator}", table, labels, rows, tuple(items))


def collect(phase):
    name = "test" if phase == "test" else "validation"
    with download("kvret") as archive:
        yield from kvret(archive, name)
    with download("sqa") as archive:
        yield from sqa(archive, name)
