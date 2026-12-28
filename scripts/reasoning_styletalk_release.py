from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain
from pathlib import PurePosixPath

from scripts.reasoning_direct_store import ROOT, file_hash, read, require
from scripts.reasoning_styletalk import DESIGN, SOURCE, canonical, read_pinned, table

PLAN = DESIGN.with_name("release.json")
SEAL = DESIGN.with_name("train_release.json")
WORK = ROOT / "out/reasoning/styletalk/release_schema"
STYLES = tuple(f"{side}_{axis}" for side in ("curr", "res") for axis in ("emotion", "speed", "volume"))
FIELDS = ("diag_id", "context", "curr_text", "res_text", "curr_audio_id", "res_audio_id")


def git_blob(data):
    prefix = f"blob {len(data)}\0".encode()
    return hashlib.sha1(prefix + data, usedforsecurity=False).hexdigest()


def plan(pin):
    require(file_hash(PLAN) == pin, "release_plan")
    config = read(PLAN)
    for name, expected in config["file_sha256"].items():
        require(file_hash(ROOT / name) == expected, "release_dependency")
    for name, expected in config["git_blobs"].items():
        require(git_blob((ROOT / name).read_bytes()) == expected, "changed_release_source")
    return config


def training_bytes(config):
    pins = config["train_sha256"]
    license_text = read_pinned(SOURCE / "LICENSE", 1079, pins["LICENSE"])
    require(b"Copyright (c) 2024 Guan-Ting (Daniel) Lin" in license_text, "notice")
    return read_pinned(SOURCE / "train.csv", 844855, pins["train.csv"])


@dataclass(frozen=True)
class Row:
    group: str
    history: str
    current: str
    reply: str
    question_path: str
    answer_path: str


def parse_rows(payload, *, literal_counts=False):
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    require(len(header) == len(FIELDS + STYLES) and set(header) == set(FIELDS + STYLES), "release_columns")
    fields = [header.index(name) for name in FIELDS]
    grouped = defaultdict(list)
    counts = {key: Counter() for key in STYLES} if literal_counts else {}
    for n, values in enumerate(reader, 1):
        require(n <= 4096 and len(values) == len(header), "row_width")
        row = Row(*(canonical(values[i]) for i in fields))
        require(row.group and all("\0" not in values[i] for i in fields), "missing_group")
        grouped[row.group].append(row)
        for field in counts:
            token = values[header.index(field)]
            require(re.fullmatch(r"[a-zA-Z_-]{1,24}", token), "label_format")
            counts[field][token] += 1
            require(len(counts[field]) <= 12, "unexpected_cardinality")
    require(bool(grouped), "empty_file")
    return dict(grouped), counts


def lexical_key(text):
    return " ".join(re.findall(r"\w+", text.casefold())) or text.casefold()


def ancestry(rows):
    for row in rows:
        yield "id", row.group
        for name, value in (("history", row.history), ("current", row.current), ("reply", row.reply)):
            if value:
                yield name, lexical_key(value)
        for path in (row.question_path, row.answer_path):
            if path:
                yield "path", str(PurePosixPath(path)).casefold()


def components(groups):
    parents = {key: key for key in groups}
    first = {}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for group, rows in sorted(groups.items()):
        for ancestor in ancestry(rows):
            left, right = root(group), root(first.setdefault(ancestor, group))
            if left != right:
                parents[max(left, right)] = min(left, right)
    return {key: root(key) for key in groups}


def usable_path(path):
    return (
        bool(path) and not path.startswith("/") and "\\" not in path
        and ".." not in path.split("/")
        and PurePosixPath(path).suffix.lower() in (".wav", ".flac", ".ogg", ".mp3", ".m4a")
    )


def issues(rows, path_counts):
    problems = set()
    if len(rows) not in (1, 2, 3):
        problems.add("unexpected_arity")
    if any(not row.history or not row.current or not row.reply for row in rows):
        problems.add("empty_text")
    if len({row.history for row in rows}) != 1:
        problems.add("mixed_history")
    if len({row.current for row in rows}) != 1:
        problems.add("mixed_current")
    if len({row.reply for row in rows}) != len(rows):
        problems.add("repeated_candidate")
    for row in rows:
        for path in (row.question_path, row.answer_path):
            if not usable_path(path):
                problems.add("invalid_path")
            if path_counts[str(PurePosixPath(path)).casefold()] > 1:
                problems.add("shared_path")
    return problems


def examine(groups, previous=None):
    roots = components(groups)
    blocked = defaultdict(set)
    reference = set(chain.from_iterable(ancestry(rows) for rows in (previous or {}).values()))
    paths = Counter(str(PurePosixPath(path)).casefold() for rows in groups.values() for row in rows
                    for path in (row.question_path, row.answer_path))
    problems = {}
    for key, rows in groups.items():
        problems[key] = issues(rows, paths)
        for ancestor in ancestry(rows):
            if ancestor in reference:
                problems[key].add("prior_" + ancestor[0])
        blocked[roots[key]].update(problems[key])
    return roots, {key: blocked[roots[key]] for key in groups}, problems


def effective_size(weights):
    return sum(weights) ** 2 / sum(n ** 2 for n in weights) if weights else 0.0


def census(groups, previous=None):
    roots, blocked, direct = examine(groups, previous)
    result = {}
    for arity in sorted({1, 2, 3, *(len(rows) for rows in groups.values())}):
        keys = [key for key, rows in groups.items() if len(rows) == arity]
        clear = [key for key in keys if not blocked[key]]
        weights = Counter(roots[key] for key in clear)
        result[str(arity)] = {
            "groups": len(keys),
            "rows": arity * len(keys),
            "components": len({roots[key] for key in keys}),
            "clean_groups": len(clear),
            "clean_components": len(weights),
            "clean_effective_n": effective_size(list(weights.values())),
            "quarantined": len(keys) - len(clear),
            "inherited_only": sum(bool(blocked[k]) and not direct[k] for k in keys),
            "direct_reasons_nonexclusive": dict(Counter(r for k in keys for r in direct[k])),
        }
    return {"rows": sum(len(x) for x in groups.values()), "groups": len(groups),
            "components": len(set(roots.values())), "arity": result}


def training_record(payload, config):
    groups, counts = parse_rows(payload, literal_counts=True)
    summary = census(groups)
    current = {axis: sorted(counts["curr_" + axis]) for axis in config["axes"]}
    header, values = table(payload)
    seen = defaultdict(set)
    indexes = [header.index("curr_" + axis) for axis in config["axes"]]
    for row in values:
        seen[row[header.index("diag_id")]].add(tuple(row[i] for i in indexes))
    same_tags = sum(len(tags) < len(groups[group]) for group, tags in seen.items())
    checks = {
        "train_shape": {k: bucket["groups"] for k, bucket in summary["arity"].items()} == config["train_groups"],
        "train_rows": summary["rows"] == config["train_rows"],
        "current_labels": current == config["axes"],
        "has_train_pairs": summary["arity"]["2"]["clean_groups"] > 0,
        "has_input_words": summary["arity"]["1"]["clean_groups"] > 0,
    }
    return {"census": summary, "training_literals": counts, "groups_repeating_current_style": same_tags,
            "checks": checks, "usable": all(checks.values())}
