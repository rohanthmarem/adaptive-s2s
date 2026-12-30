from __future__ import annotations

import csv
import hashlib
import json
import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from scripts import v6_rav_ratings_data as rav
from scripts.v6_cache import digest
from scripts.v6_perceived_strength_features import LEGACY


PLAN = Path("experiments/encoder_v6/perceived_strength_plan.json")
REGISTERED = "2f92de472b0db64ff55f67cc8692367988902055cbd6cc5b16d2f4329d2aebe2"
ROOT = Path("out/encoder_v6/perceived_strength")
META = rav.META
FRAMES = META.with_name("affect_x20_f16.npy")
MASK = META.with_name("affect_mask.npy")
CSV = Path("data/delivery/source/tabulatedVotes.csv")
BOOK = rav.ROOT / "response_008.xlsx"
EMOTIONS = ("ANG", "DIS", "FEA", "HAP", "SAD")
LEVELS = ("LO", "MD", "HI")
ACTED = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
ACTORS = tuple(range(1, 25))


def verified(path):
    if digest(PLAN) != REGISTERED:
        raise ValueError("Changed transfer design")
    expected = json.loads(PLAN.read_bytes())["cache"]["inputs"][str(path)]
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError("Absent or unverified transfer input")
    return path


def identifiers(names):
    return hashlib.sha256("".join(f"{name}\n" for name in names).encode("ascii")).hexdigest()


def official_names(actors=ACTORS):
    return tuple(
        f"03-01-{emotion:02}-{level:02}-{line:02}-{take:02}-{actor:02}.wav"
        for actor, line, emotion in product(actors, (1, 2), range(1, 9))
        for level in ((1,) if emotion == 1 else (1, 2))
        for take in (1, 2)
    )


def alignment():
    return {
        "all": identifiers(official_names()),
        "legacy": identifiers(official_names(LEGACY)),
        "legacy_actors": list(LEGACY),
        "encoding": "ASCII_official_wav_filenames_with_one_LF_after_each",
    }


def inventory():
    records = json.loads(verified(META).read_bytes())
    if (
        len(records) != 8882 or len({r["id"] for r in records}) != len(records)
        or Counter(r["corpus"] for r in records) != {"cremad": 7442, "ravdess": 1440}
    ):
        raise ValueError("Wrong cached inventory")
    return records


def active_rows(records, indices):
    ticks = np.load(verified(MASK), allow_pickle=False)
    frames = np.load(verified(FRAMES), mmap_mode="r", allow_pickle=False)
    if (
        ticks.dtype != np.bool_ or ticks.shape != (len(records), 64)
        or frames.dtype != np.dtype("<f2") or frames.shape != (len(records), 256, 42)
    ):
        raise ValueError("Unexpected v4 acoustic cache layout")
    for i in indices:
        n = records[i]["n_ticks"]
        if (
            type(n) is not int or not 1 <= n <= 64
            or not ticks[i, :n].all() or ticks[i, n:].any() or np.any(frames[i, n * 4:])
        ):
            raise ValueError("Discontinuous mask or untrimmed v4 tail")
        yield frames[i, :4 * n]


@dataclass(frozen=True)
class Training:
    indices: tuple[int, ...]
    names: tuple[str, ...]
    missing: int
    omitted: int
    actors: int

    def support(self):
        return {
            "order": identifiers(self.names),
            "clips": len(self.names),
            "speakers": self.actors,
            "triplets": len(self.names) // 3,
            "pairs": len(self.names),
            "missing_recordings": self.missing,
            "incomplete_triplets": self.omitted,
            "present_clips_in_incomplete_triplets": 3 * self.omitted - self.missing,
        }


def training(records):
    folds = {}
    available = {}
    for i, row in enumerate(records):
        if row["corpus"] != "cremad":
            continue
        speaker, fold = row["speaker"], row["fold"]
        if folds.setdefault(speaker, fold) != fold or fold not in (-1, 0, 1, 2, 3, 4):
            raise ValueError("Inconsistent training speaker assignment")
        if fold not in (0, 1, 2, 3) or row["sentence_code"] != "IEO":
            continue
        corpus, actor, line, emotion, level = row["id"].split("_")
        if (
            corpus != "cremad" or speaker != f"cremad_{actor}" or line != "IEO"
            or emotion != ACTED[row["label_idx"]] or row["id"] in available
            or (emotion != "NEU" and level not in LEVELS)
        ):
            raise ValueError("Inconsistent CREMA-D identity")
        available[row["id"]] = i
    speakers = sorted(s for s, fold in folds.items() if fold in (0, 1, 2, 3))
    if len(speakers) != 59:
        raise ValueError("Wrong training folds")
    indices = []
    names = []
    included = set()
    omitted = missing = 0
    for speaker, emotion in product(speakers, EMOTIONS):
        group = [f"{speaker}_IEO_{emotion}_{level}" for level in LEVELS]
        absent = sum(key not in available for key in group)
        if absent:
            omitted += 1
            missing += absent
            continue
        indices.extend(available[key] for key in group)
        names.extend(key.removeprefix("cremad_") for key in group)
        included.add(speaker)
    if not indices:
        raise ValueError("No complete training triplets")
    return Training(tuple(indices), tuple(names), missing, omitted, len(included))


def intensities(rows, records, train):
    selected = dict(zip(train.names, train.indices, strict=True))
    result = {}
    for row in rows:
        name = row["fileName"]
        if name not in selected or int(row[""]) // 100000 != 1:
            continue
        counts = np.array([int(row[k[0]]) for k in ACTED], np.int64)
        total = int(row["numResponses"])
        level = float(row["meanEmoResp"])
        expected = records[selected[name]]["soft_target"][:6]
        if (
            name in result or total <= 0 or (counts < 0).any() or counts.sum() != total
            or not np.allclose(counts / total, expected, atol=1e-7, rtol=0)
            or not math.isfinite(level) or not 0 <= level <= 100
        ):
            raise ValueError("Duplicate or inconsistent voice-only response")
        result[name] = level
    if result.keys() != selected.keys():
        raise ValueError("Missing voice-only training response")
    return np.array([result[k] for k in train.names], dtype=np.float64)


def training_labels(records, train):
    with verified(CSV).open(newline="") as stream:
        return intensities(csv.DictReader(stream), records, train)


def transfer_indices(records):
    verified(rav.MANIFEST)
    items = rav.records()
    index = {r["id"]: i for i, r in enumerate(records) if r["corpus"] == "ravdess"}
    names = official_names()
    if set(items) != set(names) or len(index) != len(names):
        raise ValueError("Unbalanced RAVDESS transfer population")
    indices = tuple(index[items[name]["id"]] for name in names)
    if set(indices) != set(index.values()):
        raise ValueError("Repeated or unused speech take")
    return indices


def intensity_sheet(names):
    found = [
        name for name in names
        if re.fullmatch(r"speech(?:emo(?:tion(?:al)?)?)?intensity", re.sub("[^a-z]", "", name.lower()))
    ]
    if len(found) != 1:
        raise ValueError("Expected a unique speech intensity worksheet")
    return found[0]


def _worksheet(archive):
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    sheets = workbook.findall(".//{*}sheet")
    name = intensity_sheet([s.attrib["name"] for s in sheets])
    node = next(s for s in sheets if s.attrib["name"] == name)
    relation, = [v for k, v in node.attrib.items() if k.endswith("}id")]
    links = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    target, = [
        element.attrib["Target"] for element in links
        if element.get("Id") == relation and element.get("TargetMode", "Internal") == "Internal"
    ]
    path = posixpath.normpath(posixpath.join("xl", target)).lstrip("/")
    if not re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", path):
        raise ValueError("Unexpected worksheet path")
    return name, path


def _columns(row, strings):
    result = {}
    for cell in row.findall("{*}c"):
        column = cell.attrib["r"].rstrip("0123456789")
        if column not in ("A", *"IJKLMNOPQRSTUVWXY"):
            continue
        value = cell.findtext("{*}v")
        if value is None:
            continue
        if column in result:
            raise ValueError("Repeated worksheet column")
        result[column] = strings[int(value)] if cell.get("t") == "s" else value
    return result


def read_panel(path, names):
    requested = set(names)
    ratings = {}
    header = False
    with zipfile.ZipFile(path) as archive:
        sheet, target = _worksheet(archive)
        strings = [
            "".join(node.itertext()) for node in ET.fromstring(archive.read("xl/sharedStrings.xml"))
        ]
        with archive.open(target) as stream:
            for _, row in ET.iterparse(stream):
                if not row.tag.endswith("}row"):
                    continue
                columns = _columns(row, strings)
                row.clear()
                key = columns.get("A", "")
                if key == "Filename":
                    if header or [columns[x] for x in "PQRSTUVWXY"] != [f"R{i}" for i in range(1, 11)]:
                        raise ValueError("Unexpected speech rating header")
                    header = True
                elif key.startswith("03-01-"):
                    if not header or key not in requested or key in ratings:
                        raise ValueError("Unexpected or repeated audio-only stimulus")
                    metadata = tuple(rav.ordinal(columns[x], 1, 24) for x in "IJKLMNO")
                    if metadata != tuple(map(int, key.removesuffix(".wav").split("-"))):
                        raise ValueError("Filename and worksheet codes disagree")
                    ratings[key] = [rav.ordinal(columns[x], 1, 5) for x in "PQRSTUVWXY"]
    if not header or not requested or len(requested) != len(names) or ratings.keys() != requested:
        raise ValueError("Incomplete speech intensity panel")
    return sheet, np.array([ratings[name] for name in names], dtype=np.int64)
