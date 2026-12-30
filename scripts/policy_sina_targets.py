import csv
import io
import math
import zipfile

import numpy as np

from scripts import policy_sina_build as initial
from scripts import policy_sina_match as match
from scripts import policy_sina_pack as pack
from scripts import policy_sina_rebind as binding
from scripts import policy_sina_source as source


def ratings(data, requested, audit=None):
    allowed = {row["record"]: i for i, row in enumerate(requested)}
    if not requested or len(allowed) != len(requested):
        raise ValueError("Missing or repeated P75B target key")
    table = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(next(table, ())) != initial.HEADER:
        raise ValueError("Changed P75B target schema")
    values = np.empty(len(allowed), dtype=np.float64)
    seen = set()
    ambiguous = []
    counts = {"csif_disagreements": 0, "sicv_disagreements": 0, "partition_class_disagreements": 0}
    for raw in table:
        if len(raw) != len(initial.HEADER):
            raise ValueError("Changed P75B target width")
        record = pack.private_id("record", raw[0])
        if record in seen:
            raise ValueError("Duplicate P75B target")
        seen.add(record)
        if record not in allowed:
            continue
        i = allowed[record]
        row = requested[i]
        if (
            pack.private_id("speaker", raw[1]) != row["speaker"]
            or f"S-{row['sentence']}" != raw[4] or row["style"] != raw[5]
        ):
            raise ValueError("P75B structural key changed")
        try:
            score = float(raw[7])
        except ValueError:
            raise ValueError("Nonnumeric P75B target") from None
        if not math.isfinite(score):
            raise ValueError("Nonfinite P75B target")
        values[i] = score
        if audit is not None:
            stem = match.stem(raw[0])
            fields = binding.STEM.fullmatch(stem)
            if not fields:
                raise ValueError("Unknown P75B recording format")
            if int(fields[4]) != row["sentence"]:
                if fields[4] != "3" or row["sentence"] != 4:
                    raise ValueError("Unexpected P75B script conflict")
                ambiguous.append(i)
            for family in ("csif", "sicv"):
                counts[family + "_disagreements"] += int((score > 0) != audit[family][stem])
            counts["partition_class_disagreements"] += int(audit["csif"][stem] != audit["sicv"][stem])
    if not allowed.keys() <= seen:
        raise ValueError("Incomplete P75B targets")
    if audit is None:
        return values
    if len(seen) != len(requested) or len(ambiguous) != 1 or any(len(v) != len(seen) for v in audit.values()):
        raise ValueError("P75B evaluation scope changed")
    return values, ambiguous[0], counts


def partition_classes(archive):
    polarity = {"csif": {}, "sicv": {}}
    for family, prefixes in initial.FOLDS.items():
        for prefix in prefixes:
            for tag in ("NS", "S"):
                raw = archive.read(f"{prefix}-{tag}.csv").decode("utf-8-sig")
                for line in csv.reader(io.StringIO(raw, newline=""), strict=True):
                    if len(line) != 1:
                        raise ValueError("Unexpected P75B class partition format")
                    key = match.stem(line[0])
                    if key in polarity[family]:
                        raise ValueError("Duplicate P75B class key")
                    polarity[family][key] = tag == "S"
    return polarity


def training(rows):
    files = initial.pins()
    with initial.file(source.METADATA, files[source.METADATA]) as stream:
        return ratings(stream.read(), rows)


def evaluation(rows):
    files = initial.pins()
    with (
        initial.file(source.METADATA, files[source.METADATA]) as meta,
        initial.file(source.PARTS, files[source.PARTS]) as parts,
        zipfile.ZipFile(parts) as archive,
    ):
        return ratings(meta.read(), rows, partition_classes(archive))
