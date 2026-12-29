import argparse
import hashlib
import json
import re
import stat
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
EXP = BASE / "experiments" / "encoder_v6"
SOURCE = json.loads((EXP / "aeq_source_plan.json").read_text())
SCHEMA = json.loads((EXP / "aeq_identity_plan.json").read_text())["schema"]
ARCHIVE = BASE / "out" / "encoder_v6" / "aeq" / SOURCE["source"]["filename"]
JSON = SCHEMA["folder"] + SCHEMA["annotations"]
AUDIO = SCHEMA["folder"] + SCHEMA["audio"]
RESULT = EXP / "aeq_source.json"
CONDITIONS = SCHEMA["conditions"]


def require(ok, name):
    if not ok:
        raise ValueError(name)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    require(path.is_file() and not path.is_symlink(), "archive file")
    require(
        path.stat().st_size == expected["bytes"] <= SOURCE["limits"]["raw_bytes"], "archive bytes"
    )
    require(digest(path) == expected["sha256"], "archive digest")


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate field")
    return obj


def normalized(text):
    require(isinstance(text, str), "text type")
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def number(key):
    require(isinstance(key, str), "id type")
    m = re.fullmatch(r"[A-Za-z]+_[A-Za-z]+([0-9]{1,6})", key)
    require(m and int(m[1]) > 0, "id syntax")
    return int(m[1])


def directory(z, strict):
    limits = SOURCE["limits"]
    files = z.infolist()
    count = len(files)
    size = sum(f.file_size for f in files)
    require(0 < count <= limits["directory_entries"], "entry count")
    require(0 < size <= limits["uncompressed_bytes"], "expansion bytes")
    if strict:
        require(
            (count, size) == (SCHEMA["all_zip_members"], SCHEMA["uncompressed_bytes"]),
            "directory pin",
        )
    checked = set()
    waves = []
    for f in files:
        name = f.filename
        require(name == f.orig_filename and name not in checked, "duplicate or hidden name")
        checked.add(name)
        parts = name.removesuffix("/").split("/")
        require(
            len(parts) <= limits["depth"] and not any(k in ("", ".", "..") for k in parts), "path"
        )
        require(not any(c in name for c in ("\\", ":", "\0")), "separator")
        require(
            not f.flag_bits & 1 and f.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
            "codec",
        )
        require(stat.S_IFMT(f.external_attr >> 16) in (0, stat.S_IFDIR, stat.S_IFREG), "entry type")
        require(f.file_size <= limits["expansion"] * max(f.compress_size, 1), "ratio")
        if name.startswith(AUDIO) and name.casefold().endswith(".wav"):
            require("/" not in name[len(AUDIO) :], "audio path")
            waves.append(name)
    require(JSON in checked and 0 < z.getinfo(JSON).file_size <= 1048576, "annotation size")
    if strict:
        require(len(waves) == SCHEMA["files"], "audio count")
    return sorted(waves)


def records(z):
    require(0 < z.getinfo(JSON).file_size <= 1048576, "annotation size")
    rows = json.loads(z.read(JSON), object_pairs_hook=unique)
    require(isinstance(rows, list) and len(rows) > 0, "row list")
    keys = {"Context"} | {
        f"{label}_{field}" for label in CONDITIONS.values() for field in ("explanation", "response")
    }
    for row in rows:
        require(isinstance(row, dict) and set(row) == set(SCHEMA["fields"]), "fields")
        require(
            isinstance(row["contexts"], dict) and set(row["contexts"]) == keys, "context fields"
        )
    return rows


def inventory(names):
    mapped = defaultdict(list)
    counts = Counter()
    for name in names:
        m = re.fullmatch(r"([A-Za-z]+)_([0-9]+)-([0-9]+)_([0-9]{4})\.wav", name[len(AUDIO) :])
        require(m and 0 < int(m[4]), "audio filename")
        tone = m[1].casefold()
        require(tone in CONDITIONS or tone == SCHEMA["other"], "unknown tone")
        counts[tone] += 1
        mapped[(int(m[4]), tone)].append(name)
    return mapped, counts


def inspect(z, strict=True):
    waves = directory(z, strict)
    rows = records(z)
    if strict:
        require(len(rows) == SCHEMA["rows"], "script count")
    mapped, counts = inventory(waves)
    ids = Counter(number(row["id"]) for row in rows)
    texts = Counter(normalized(row["text"]) for row in rows)
    contexts = Counter(normalized(row["contexts"]["Context"]) for row in rows)
    reasons, coverage, refs = Counter(), Counter(), Counter()
    linked = {}
    field_counts = Counter()
    for row in rows:
        index = number(row["id"])
        c = row["contexts"]
        values = {
            "text": [normalized(row["text"])],
            "context": [normalized(c["Context"])],
            "response": [normalized(c[f"{key}_response"]) for key in CONDITIONS.values()],
            "explanation": [normalized(c[f"{key}_explanation"]) for key in CONDITIONS.values()],
        }
        issues = set()
        for field, parts in values.items():
            if not all(parts):
                issues.add("empty_" + field)
            field_counts[field] += sum(bool(v) for v in parts)
        refs.update(values["response"])
        if len(set(values["response"])) != len(CONDITIONS):
            issues.add("duplicate_response")
        if ids[index] != 1:
            issues.add("duplicate_id")
        if texts[values["text"][0]] != 1:
            issues.add("duplicate_text")
        if contexts[values["context"][0]] != 1:
            issues.add("duplicate_context")
        candidates = {}
        for tone in CONDITIONS:
            options = mapped.get((index, tone), [])
            if len(options) == 1:
                candidates[tone] = options[0]
            else:
                issues.add("missing" if not options else "ambiguous")
        coverage[str(len(candidates))] += 1
        if issues:
            reasons.update(issues)
        else:
            linked[index] = candidates
    sizes = [len(key.split()) for key in refs]
    estimate = {
        "groups": len(rows),
        "ids": len(ids),
        "texts": len(texts),
        "contexts": len(contexts),
        "nonempty": dict(field_counts),
        "distinct_responses": len(refs),
        "reference_words": [min(sizes), max(sizes)],
        "wave_files": len(waves),
        "conditions": dict(counts),
        "duplicates": sum(k > 1 for k in map(len, mapped.values())),
        "unknown": sum(
            len(v) for (key, t), v in mapped.items() if key not in ids and t in CONDITIONS
        ),
        "extra": len(waves) - len(linked) * len(CONDITIONS),
        "unique_member_coverage": dict(coverage),
        "complete": len(linked),
        "reasons": dict(reasons),
        "speaker_field": False,
        "source_audio_read": False,
        "transcript_matches_audio_verified": False,
    }
    return estimate, dict(sorted(linked.items()))


def receipt(verify_only):
    verify(ARCHIVE, SOURCE["source"])
    with zipfile.ZipFile(ARCHIVE) as z:
        counts, links = inspect(z)
        annotations = hashlib.sha256(z.read(JSON)).hexdigest()
    result = {
        "source": SOURCE["source"],
        "paper": SOURCE["paper"]["doi"],
        "annotations": annotations,
        "schema": 1,
        "study": "aeq_source",
        "files": {
            str(path.relative_to(BASE)): digest(path)
            for path in (
                EXP / "aeq_source_plan.json",
                EXP / "aeq_identity_plan.json",
                Path(__file__).resolve(),
                BASE / "tests/test_v6_aeq_source.py",
            )
        },
        "counts": counts,
        "links": hashlib.sha256(json.dumps(links, sort_keys=True).encode()).hexdigest(),
        "metric": None,
        "promotion": False,
    }
    raw = json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if verify_only:
        require(RESULT.read_text() == raw, "aggregate replay")
    else:
        with RESULT.open("x") as target:
            target.write(raw)
    print(len(links), len(links) * len(CONDITIONS), result["links"], verify_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    receipt(parser.parse_args().verify)
