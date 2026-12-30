import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter
from contextlib import contextmanager

from scripts import policy_sina_cohort as cohort
from scripts import policy_sina_common as common
from scripts import policy_sina_match as match
from scripts import policy_sina_pack as pack
from scripts import policy_sina_pcm as pcm
from scripts import policy_sina_source as source


INSPECTION = "dd3b8ba98026db2af4f780081c48cd22ecc9e7ccf1a85a88488d90540ffe4221"
HEADER = (
    "audio_file_name", "speaker_id", "speaker_gender", "speaker_age", "sentence_id",
    "sentence_type", "goldenstandard_class", "goldenstandard_value", "number_of_annotators",
)
STYLES = {
    "mono": "monotonic", "monotonous": "monotonic", "monotone": "monotonic",
    "monotonic": "monotonic", "stress": "stress", "stressed": "stress",
    "slow": "slow", "fast": "fast",
}
FOLDS = {
    "csif": {"C-SIF/train": "train", "C-SIF/val": "validation", "C-SIF/test": "test"},
    "sicv": {f"SICV/fold{i}": i for i in (1, 2, 3)},
}


def read_table(data):
    rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(next(rows, ())) != HEADER:
        raise ValueError("P75 metadata header changed")
    for row in rows:
        if len(row) != len(HEADER):
            raise ValueError("P75 metadata width changed")
        yield row[0].strip(), row[1].strip(), row[4].strip(), row[5].strip()


def sentence_id(raw):
    result = re.fullmatch(r"(?:(?:sentence|sent|s)[ _-]?)?0*([1-6])(?:\.0)?", raw, re.IGNORECASE)
    return int(result[1]) if result else None


def metadata(data):
    result = []
    scripts = set()
    styles = set()
    for record, speaker, sentence, style in read_table(data):
        scripts.add(sentence)
        styles.add(style)
        result.append((record, (speaker, sentence_id(sentence), STYLES.get(style.lower()))))
    fields = {
        "rows": len(result),
        "distinct_speakers": len({v[0] for _, v in result}),
        "distinct_sentences": len(scripts),
        "distinct_sentence_types": len(styles),
        "unknown_sentences": sum(v[1] is None for _, v in result),
        "unknown_sentence_types": sum(v[2] is None for _, v in result),
        "style_counts": dict(Counter(v[2] or "unknown" for _, v in result)),
    }
    return result, fields


def union_folds(archive):
    entries, _ = source.members(archive, False)
    paths = {
        f"{name}-{suffix}.csv": (family, fold)
        for family, names in FOLDS.items() for name, fold in names.items() for suffix in ("NS", "S")
    }
    if {item.filename for item in entries} != paths.keys():
        raise ValueError("Unexpected P75 partition layout")
    result = {family: [] for family in FOLDS}
    for item in entries:
        family, fold = paths[item.filename]
        data = archive.read(item).decode("utf-8-sig")
        for row in csv.reader(io.StringIO(data, newline=""), strict=True):
            if len(row) != 1 or not row[0].strip():
                raise ValueError("Expected one nonempty P75 recording key per line")
            result[family].append((row[0].strip(), fold))
    return {family: sorted(items) for family, items in result.items()}


def bind(data, waves, partitions, reference):
    meta, fields = metadata(data)
    entries, _ = source.members(waves, True)
    names = [item.filename for item in entries]
    folds = union_folds(partitions)
    rows, join = match.join(meta, names, folds)
    report = {"fields": fields, "join": join, "issues": []}
    if not rows:
        report["issues"].append("non_bijective_recording_join")
    if fields["unknown_sentences"] or fields["unknown_sentence_types"]:
        report["issues"].append("unrecognized_sentence_or_delivery")
    if fields["distinct_sentences"] != reference["scripts"] or fields["distinct_sentence_types"] != len(reference["styles"]):
        report["issues"].append("unexpected_category_count")
    if not report["issues"]:
        report["coverage"] = cohort.panel(rows, reference)
        report["issues"].extend(report["coverage"]["issues"])
    if report["issues"]:
        return [], report
    return sorted(rows, key=lambda row: row.record), report


def pins():
    original, stamp = common.receipt("source.json")
    if stamp != INSPECTION or original["sources"] != common.sources(source.__file__):
        raise ValueError("P75 inspection or inspector changed")
    return original["files"]


@contextmanager
def file(filename, expected):
    with source.verified(source.RELEASE, filename, expected["md5"]) as (stream, actual):
        if actual != expected:
            raise ValueError("P75 release changed after inspection")
        yield stream


@contextmanager
def bound():
    files = pins()
    plan = source.spec()
    binding = common.sources(__file__, source.__file__, cohort.__file__, match.__file__)
    with (
        file(source.METADATA, files[source.METADATA]) as meta,
        file(source.PARTS, files[source.PARTS]) as parts,
        file(source.AUDIO, files[source.AUDIO]) as audio,
        zipfile.ZipFile(parts) as partitions,
        zipfile.ZipFile(audio) as waves,
    ):
        rows, summary = bind(meta.read(), waves, partitions, plan["reference_audit"])
        yield waves, rows, {
            "stage": "label_blind_census",
            "inspection_sha256": INSPECTION,
            "sources": binding,
            **summary,
        }


def census():
    with bound() as (_, rows, report):
        if not rows:
            common.publish("census_hold.json", report)
            raise ValueError("Unresolved P75 census")
        return common.publish("census.json", report)


def freeze():
    previous, stamp = common.receipt("census.json")
    with bound() as (waves, rows, report):
        if not rows or previous != {"protocol_sha256": common.PLAN_SHA, **report}:
            raise ValueError("P75 census changed or not admissible")
        return pack.materialize(waves, rows, {
            "inspection_sha256": INSPECTION,
            "census_sha256": stamp,
            "sources": {**previous["sources"], **common.sources(pack.__file__, pcm.__file__)},
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("census", "freeze"))
    args = parser.parse_args()
    try:
        result = {"census": census, "freeze": freeze}[args.stage]()
        print(json.dumps({"stage": args.stage, "sha256": result}, sort_keys=True))
    except Exception as error:
        message = str(error) if type(error) is ValueError and str(error).startswith(("P75 ", "Unexpected P75", "Unresolved P75")) else type(error).__name__
        raise SystemExit("P75 hold. " + message) from None
