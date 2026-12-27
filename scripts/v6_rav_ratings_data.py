import argparse
import hashlib
import io
import json
import re
import subprocess
import wave
import xml.etree.ElementTree as ET
import zipfile
from array import array
from collections import Counter
from pathlib import Path

from scripts.v6_cache import digest

ROOT = Path("out/encoder_v6/rav_listeners")
EXPERIMENT = Path("experiments/encoder_v6")
PLAN = EXPERIMENT / "rav_ratings_plan.json"
LOCK = EXPERIMENT / "rav_ratings_key.json"
SPEC = json.loads(PLAN.read_bytes())
INFO = SPEC["identity"]
CODES = SPEC["coding"]
META = Path("out/causal_prosody_v4/cache/affect_meta.json")
MANIFEST = Path("out/real/ravdess/manifest.json")
DEVELOPMENT = ROOT / "development.json"


def source(name):
    path = ROOT / name
    _, size, expected = SPEC["sources"][name]
    if path.stat().st_size != size or digest(path) != expected:
        raise ValueError("Different ratings source or PCM archive")
    return path


def filename(stimulus):
    actor = stimulus["voice"]
    level = stimulus["intensity"]
    s, r = stimulus["sentence"], int(stimulus["repetition"])
    index = INFO["labels"].index(stimulus["emotion"])
    emotion = INFO["filename_to_label"].index(index) + 1
    if (
        not re.fullmatch("a[0-9]{2}", actor)
        or not 1 <= int(actor[1:]) <= INFO["actors"]
        or s not in (0, 1)
        or r not in (1, 2)
        or level not in ("normal", "strong")
        or (emotion == 1 and level != "normal")
    ):
        raise ValueError("Inconsistent RAVDESS filename")
    return (
        f"03-01-{emotion:02}-0{1 + (level == 'strong')}-0{s + 1}-0{r}-{actor[1:]}.wav"
    )


def pcm(raw):
    with wave.open(io.BytesIO(raw), "rb") as f:
        if (
            f.getnchannels() not in (1, 2)
            or f.getsampwidth() != 2
            or f.getframerate() != INFO["sample_rate"]
        ):
            raise ValueError("Expected 48 kHz mono or duplicate-channel PCM16")
        audio = f.readframes(f.getnframes())
        if not audio or len(audio) != f.getnframes() * 2 * f.getnchannels():
            raise ValueError("Truncated speech recording")
        if f.getnchannels() == 2:
            samples = array("h", audio)
            left = samples[::2]
            if left != samples[1::2]:
                raise ValueError("Different PCM channels")
            return left.tobytes()
        return audio


def unique(pairs):
    records = {}
    for key, value in pairs:
        if key in records:
            raise ValueError("Duplicate stimulus")
        records[key] = value
    return records


def records():
    if digest(META) != INFO["metadata"] or digest(MANIFEST) != INFO["manifest"]:
        raise ValueError("Original file or speaker partition changed")
    items = unique(
        ("ravdess_" + Path(s["file"]).stem, s)
        for s in json.loads(MANIFEST.read_bytes())
    )
    cached = [r for r in json.loads(META.read_bytes()) if r["corpus"] == "ravdess"]
    if (
        set(items) != {r["id"] for r in cached}
        or len(cached) != len(items)
        or len(cached) != 1440
    ):
        raise ValueError("Unexpected RAVDESS population")
    result = {}
    for row in cached:
        s = items[row["id"]]
        name = filename(s)
        actor = int(s["voice"][1:])
        fold = row["fold"]
        if (
            row["path"] != s["file"]
            or name in result
            or row["speaker"] != "ravdess_" + s["voice"]
            or row["label"] != s["emotion"]
            or INFO["labels"][row["label_idx"]] != s["emotion"]
            or (fold == -1) != (actor in SPEC["splits"]["test_actors"])
            or (fold == 4) != (actor in SPEC["splits"]["validation_actors"])
            or fold not in {-1, 0, 1, 2, 3, 4}
        ):
            raise ValueError("Stimulus identity or split mismatch")
        result[name] = {
            "id": row["id"],
            "label": row["label_idx"],
            "actor": actor,
            "path": row["path"],
            "split": {-1: "test", 4: "validation"}.get(fold, "train"),
        }
    if set(Counter(r["actor"] for r in result.values()).values()) != {60}:
        raise ValueError("Unbalanced speaker coverage")
    return result


def verify_pcm(items):
    signature = hashlib.sha256()
    total = 0
    with zipfile.ZipFile(source("Audio_Speech_Actors_01-24.zip")) as z:
        for name, row in sorted(items.items()):
            path = f"Actor_{row['actor']:02}/{name}"
            original = pcm(z.read(path))
            audio = pcm(Path(row["path"]).read_bytes())
            if audio != original:
                raise ValueError(f"Speech waveform mismatch: {name}")
            total += len(original) // 2
            signature.update(name.encode())
            signature.update(hashlib.sha256(original).digest())
    return {"files": len(items), "samples": total, "signature": signature.hexdigest()}


def ordinal(cell, low, high):
    value = float(cell)
    if not value.is_integer() or not low <= value <= high:
        raise ValueError("Invalid rating")
    return int(value)


def speech(path, sheet, valid):
    with zipfile.ZipFile(path) as z:
        strings = [
            "".join(c.itertext()) for c in ET.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        names = [
            s.get("name")
            for s in ET.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet")
        ]
        index = names.index(sheet) + 1
        count = 3 if sheet != "Spech" else 2
        with z.open(f"xl/worksheets/sheet{index}.xml") as f:
            for _, row in ET.iterparse(f):
                if not row.tag.endswith("}row"):
                    continue
                row_index = int(row.get("r"))
                columns = {}
                for c in row:
                    v = c.findtext("{*}v")
                    if v is None:
                        continue
                    ref = c.get("r").rstrip("0123456789")
                    columns[ref] = strings[int(v)] if c.get("t") == "s" else v
                    if row_index > count and ref == "A" and columns["A"] not in valid:
                        break
                row.clear()
                if row_index == count and (
                    columns["A"] != "Filename"
                    or (
                        count == 3
                        and [columns[k] for k in "PQRSTUVWXY"]
                        != [f"R{i}" for i in range(1, 11)]
                    )
                    or (
                        count == 2
                        and [columns[k] for k in "IJKL"]
                        != [
                            "Category Time1",
                            "Category Time2",
                            "Correct Time1",
                            "Correct Time2",
                        ]
                    )
                ):
                    raise ValueError("Different rating columns")
                if row_index <= count or columns.get("A") not in valid:
                    continue
                key = columns["A"]
                if count == 3:
                    file_ids = [int(i) for i in key[:-4].split("-")]
                    if file_ids != [ordinal(columns[c], 1, 24) for c in "IJKLMNO"]:
                        raise ValueError("Inconsistent official stimulus codes")
                    limits = (0, 1) if sheet == "Speech_RawAccuracy" else (1, 9)
                    yield key, [ordinal(columns[c], *limits) for c in "PQRSTUVWXY"]
                else:
                    yield (
                        key,
                        (
                            [ordinal(columns[c], 1, 9) for c in "IJ"],
                            [ordinal(columns[c], 0, 1) for c in "KL"],
                        ),
                    )


def responses(items):
    validity = source("response_008.xlsx")
    repeat = source("response_007.xlsx")
    keys = set(items)
    categories = unique(speech(validity, CODES["validity_sheet"], keys))
    correct = unique(speech(validity, "Speech_RawAccuracy", keys))
    twice = unique(speech(repeat, CODES["retest_sheet"], keys))
    if not keys == categories.keys() == correct.keys() == twice.keys():
        raise ValueError(
            f"Incomplete mapping: {len(keys)}, {len(categories)}, {len(correct)}, {len(twice)}"
        )
    return {"validity": {k: (categories[k], correct[k]) for k in keys}, "retest": twice}


def encode(labels, mapping):
    if any(not 1 <= i <= 9 for i in labels):
        raise ValueError("Unknown response category")
    return [None if i == CODES["none"] else mapping["indices"][i - 1] for i in labels]


def errors(mapping, rows):
    both = mapping["rule"] == "exact_or_neutral_calm"
    return sum(
        (label == value or (both and label in {4, 6} and value in {4, 6})) != marked
        for label, choices, correct in rows
        for value, marked in zip(encode(choices, mapping), correct, strict=True)
    )


def coding(rows):
    if not rows:
        raise ValueError("Empty training stimuli")
    candidates = []
    for order, indices in zip(
        CODES["order"], CODES["category_candidates"], strict=True
    ):
        for rule in CODES["correctness_options"]:
            candidate = {"order": order, "indices": indices, "rule": rule}
            candidates.append(candidate | {"mismatches": errors(candidate, rows)})
    winner = min(candidates, key=lambda r: r["mismatches"])
    if any(
        other["order"] != winner["order"]
        and other["mismatches"] == winner["mismatches"]
        for other in candidates
    ):
        raise ValueError("Response coding ambiguous")
    return winner | {
        "n": sum(len(v) for _, v, _ in rows),
        "checks": [[r[k] for k in ("order", "rule", "mismatches")] for r in candidates],
    }


def mass(values):
    counts = Counter(i for i in values if i is not None)
    if not counts:
        return None
    return [counts[i] / counts.total() for i in range(8)]


def transcript(items, raw, scheme):
    return {r["id"]: encode(raw[k][0], scheme) for k, r in items.items()}


def freeze():
    items = records()
    pcm_result = verify_pcm(items)
    development = {k: r for k, r in items.items() if r["split"] != "test"}
    raw = responses(development)
    schemes = {
        tag: coding(
            [
                (row["label"], *group[k])
                for k, row in development.items()
                if row["split"] == "train"
            ]
        )
        for tag, group in raw.items()
    }
    named = transcript(development, raw["validity"], schemes["validity"])
    summary = {}
    for split in ("train", "validation"):
        pool = [named[r["id"]] for r in development.values() if r["split"] == split]
        summary[split] = {
            "n": len(pool),
            "none": sum(v.count(None) for v in pool),
            "no_named": sum(mass(v) is None for v in pool),
        }
    ROOT.mkdir(parents=True, exist_ok=True)
    obj = {k: mass(v) for k, v in sorted(named.items())}
    write_once(DEVELOPMENT, obj)
    lock = {
        "plan": digest(PLAN),
        "source": digest(Path(__file__)),
        "scheme": schemes,
        "pcm": pcm_result,
        "training": digest(DEVELOPMENT),
        "summary": summary,
    }
    write_once(LOCK, lock)
    print(json.dumps(lock), flush=True)


def write_once(path, value):
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError("Changed ratings lock")
        return
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def committed(path):
    if (
        subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"])
        != path.read_bytes()
    ):
        raise ValueError("Missing committed ratings lock")
    return json.loads(path.read_bytes())


def verified():
    item = committed(LOCK)
    if (
        digest(PLAN) != item["plan"]
        or digest(Path(__file__)) != item["source"]
        or digest(DEVELOPMENT) != item["training"]
    ):
        raise ValueError("Inconsistent response identity")
    return item


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["freeze"])
    cli.parse_args()
    freeze()
