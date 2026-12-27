import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from scripts.v6_cache import digest


ROOT = Path("out/encoder_v6/prosem")
RESULTS = Path("experiments/encoder_v6")
PLAN = RESULTS / "prosem_plan.json"
SPEC = json.loads(PLAN.read_bytes())
DATA = SPEC["dataset"]
SPLITS = tuple(DATA["splits"])
SPEAKERS = tuple(DATA["speakers"])
LABELS = tuple(DATA["labels"])
ARCHIVE = ROOT / "recordings.zip"
WORKBOOK = ROOT / "text.original"


def other(speaker):
    if speaker not in SPEAKERS:
        raise ValueError("Unknown reader")
    return SPEAKERS[1 - SPEAKERS.index(speaker)]


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Receipt mismatch for {path}")
    return json.loads(data)


def committed(path):
    raw = subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"])
    if raw != path.read_bytes():
        raise ValueError(f"Commit {path} before proceeding")
    return hashlib.sha256(raw).hexdigest()


def receipt(name):
    if "prosem_" + name not in SPEC["seals"]:
        raise ValueError("Unknown ProSem receipt")
    return RESULTS / ("prosem_" + name + ".json")


def read(name):
    path = receipt(name)
    data = checked(path, committed(path))
    if data.get("plan") != committed(PLAN):
        raise ValueError("Protocol mismatch")
    return data


def write_json(path, data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if raw.encode("utf-8") != path.read_bytes():
            raise ValueError(f"Cannot overwrite locked file {path}")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(raw, encoding="utf-8")
    temp.replace(path)


def seal(name, data):
    if "plan" in data:
        raise ValueError("Reserved plan key")
    write_json(receipt(name), {"plan": committed(PLAN), **data})


def split_file(directory, speaker, part, suffix=".npz"):
    if speaker not in SPEAKERS or part not in SPLITS:
        raise ValueError("Invalid ProSem partition")
    return ROOT / directory / f"{speaker}_{part}{suffix}"


def parts():
    for speaker in SPEAKERS:
        for part in SPLITS:
            yield speaker, part


def compact(text):
    return "".join(text.split())


@dataclass(frozen=True)
class Example:
    number: int
    predicate: str
    text: str
    label: int
    english: str = ""

    @property
    def group(self):
        return sha("utterance:" + compact(self.text))

    def filename(self, speaker):
        if speaker not in SPEAKERS:
            raise ValueError("Unknown recording directory")
        return f"{speaker}/{self.number}.wav"

    def key(self, speaker):
        return sha("prosem-wave:" + self.filename(speaker))


def read_rows(info, spoken):
    examples = []
    predicate = ""
    for i, (row, recording) in enumerate(zip(info, spoken, strict=True)):
        if re.search("[가-힣]", row.get("A", "")):
            predicate = compact(row["A"])
        if (
            not predicate
            or int(recording["A"]) != i
            or (row["C"], row["D"], row["E"])
            != (recording["B"], recording["C"], recording["D"])
        ):
            raise ValueError("Workbook and recording script do not agree")
        examples.append(Example(i, predicate, row["C"], LABELS.index(row["D"]), recording["D"].strip()))
    return examples


def workbook(path=WORKBOOK):
    if digest(path) != DATA["text_sha"]:
        raise ValueError("Wrong ProSem annotation edition")
    with ZipFile(path) as archive:
        shared = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = ["".join(e.itertext()) for e in shared]

        def sheet(number):
            root = ET.fromstring(archive.read(f"xl/worksheets/sheet{number}.xml"))
            for i, row in enumerate(root.iterfind(".//{*}row"), 1):
                if int(row.attrib["r"]) != i:
                    raise ValueError("Missing ProSem spreadsheet row")
                fields = {}
                for cell in row.iterfind("{*}c"):
                    value = cell.findtext("{*}v")
                    if value is not None:
                        column = re.sub(r"\d", "", cell.attrib["r"])
                        fields[column] = strings[int(value)] if cell.get("t") == "s" else value
                yield fields

        return read_rows(sheet(2), sheet(3))


def inventory(rows):
    ids = sorted(r.number for r in rows)
    grouped = defaultdict(list)
    for row in rows:
        if not (re.fullmatch(r"[가-힣 ]+", row.text) and 0 <= row.label < len(LABELS)):
            raise ValueError("Expected Korean text without punctuation and a known act")
        grouped[row.group].append(row)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Repeated or missing recording index")
    counts = []
    wh_yn = 0
    for group in grouped.values():
        acts = {x.label for x in group}
        if (
            len(acts) != len(group)
            or not 2 <= len(group) <= 4
            or len({(x.predicate, x.text) for x in group}) != 1
        ):
            raise ValueError("Inconsistent same-words group")
        counts.append(len(acts))
        wh_yn += {LABELS.index("wh"), LABELS.index("yn")} <= acts
    return {
        "ids_sha": sha(",".join(map(str, ids))),
        "rows": len(rows),
        "pairs": sum(n * (n - 1) // 2 for n in counts),
        "predicates": len({x.predicate for x in rows}),
        "phrases": len(counts),
        "wh_yn": wh_yn,
    }


def partition(rows):
    study = inventory(rows)
    predicates = sorted({x.predicate for x in rows}, key=lambda p: sha("v6-prosem:" + p))
    if study["phrases"] != DATA["phrases"] or 2 * len(rows) != DATA["total_audio"]:
        raise ValueError("Incorrect audio population")
    output = {}
    start = 0
    for part, spec in DATA["splits"].items():
        end = start + spec["predicates"]
        keep = set(predicates[start:end])
        subset = [r for r in rows if r.predicate in keep]
        if inventory(subset) != spec or len({r.label for r in subset}) != len(LABELS):
            raise ValueError(f"Predicate split changed for {part}")
        output[part] = subset
        start = end
    if start != len(predicates):
        raise ValueError("Unassigned predicates")
    return output


def ordered(rows, speaker):
    return sorted(rows, key=lambda x: x.key(speaker))


def manifest(rows, speaker):
    return [
        {"key": x.key(speaker), "file": x.filename(speaker)}
        for x in ordered(rows, speaker)
    ]


def prepare():
    rows = partition(workbook())
    spec = {}
    for speaker, part in parts():
        entries = ordered(rows[part], speaker)
        waves = manifest(entries, speaker)
        files = {"waves": waves, "scripts": [{"key": x.key(speaker), "text": x.text} for x in entries]}
        truth = [
            {"key": x.key(speaker), "group": x.group, "label": x.label, "predicate": sha(x.predicate)}
            for x in entries
        ]
        files["holdout" if part == "test" else "targets"] = truth
        for name, records in files.items():
            path = split_file(name, speaker, part, ".json")
            write_json(path, records)
            spec[str(path)] = digest(path)
    write_json(ROOT / "manifest.json", {"files": spec, "plan": committed(PLAN)})
    return spec


def meta(directory, speaker, part, hashes):
    path = split_file(directory, speaker, part, ".json")
    return checked(path, hashes[str(path)])


def verify_directory(archive):
    expected = {
        f"{speaker}/{i}.wav"
        for speaker in SPEAKERS
        for i in range(DATA["total_audio"] // 2)
    }
    members = archive.infolist()
    if (
        len(members) != len(expected)
        or {x.filename for x in members} != expected
        or len({x.CRC for x in members}) != len(expected)
        or any(not 40000 < x.file_size < 600000 for x in members)
    ):
        raise ValueError("Unexpected or duplicate audio records in ProSem")


def verify_zip(path=ARCHIVE):
    if path.stat().st_size != DATA["archive_bytes"]:
        raise ValueError("Audio transfer incomplete")
    with path.open("rb") as f:
        f.seek(-1048576, 2)
        if hashlib.sha256(f.read()).hexdigest() != DATA["last_1048576_sha"]:
            raise ValueError("ProSem directory changed")
    with ZipFile(path) as archive:
        verify_directory(archive)
    return digest(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "verify"))
    step = parser.parse_args().phase
    if step == "prepare":
        print("metadata files", len(prepare()), digest(ROOT / "manifest.json"))
    else:
        print("archive", verify_zip())
