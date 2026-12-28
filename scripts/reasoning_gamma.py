from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import signal
import stat
import sys
import time
import unittest
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path, PurePosixPath

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.reasoning_direct_store import ROOT, file_hash, read, require, save, timestamp
from scripts.reasoning_multicat_stage import Monitor, Stop, get

PROTOCOL = ROOT / "experiments/reasoning/gamma/protocol.json"
PRIVATE = ROOT / "out/reasoning/gamma"
TRAIN = re.compile(r"Grp(0[123])_(Quiet|(?:Babble[_ -]?)?(?:55|65)(?:[_ -]?dB)?|iLombard)_aligned\.csv", re.I)
PEOPLE = range(1, 5)
TIERS = {
    "tcu": {"tcu", "turnconstructionunit"},
    "backchannel": {"backchannel", "bc"},
    "repair": {"conversationalrepair", "repair"},
    "fta": {"fta", "floortransferattempt", "floortransferattempts", "floortransferattemptfta"},
    "words": {"transcript", "transcription", "utterancetext"},
    "parallel": {"pd", "paralleldyads", "paralleldyad"},
}


def training_members(archive, limit):
    train = {}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        match = TRAIN.fullmatch(path.name)
        if not match or "__MACOSX" in path.parts:
            continue
        require(not path.is_absolute() and ".." not in path.parts and "\\" not in member.filename
                and not member.is_dir() and not stat.S_ISLNK(member.external_attr >> 16)
                and not member.flag_bits & 1, "unsafe_member")
        group, condition = match.groups()
        require(all(re.fullmatch(rf"Aligned[_ ]Annotations|Grp{group}(?:_FRJ)?", folder, re.I)
                    for folder in path.parts[:-1]), "mixed_group")
        key = group, re.sub(r"babble|db|[_ -]", "", condition.lower())
        require(key not in train, "duplicate_train")
        train[key] = member
    require(len(train) == 12, "unseparated_training")
    require(sum(x.file_size for x in train.values()) <= limit, "inflation")
    return [train[key] for key in sorted(train)]


def schema(line, report):
    require(0 < len(line) <= 8192, "header_size")
    header = line.decode("utf-8-sig")
    delimiter = max(",;\t", key=header.count)
    columns = [re.sub("[^a-z0-9]", "", field.lower()) for field in next(csv.reader([header], delimiter=delimiter))]
    require(len(set(columns)) == len(columns), "ambiguous_header")
    fields = {}
    for tier, aliases in TIERS.items():
        for p in PEOPLE:
            hits = [i for i, col in enumerate(columns) if any(col in (f"p{p}{k}", f"{k}p{p}") for k in aliases)]
            require(len(hits) <= 1, "ambiguous_tier")
            if hits:
                fields[p, tier] = hits[0]
    report["participant_columns"] = {t: sum((p, t) in fields for p in PEOPLE) for t in TIERS}
    other = [c for i, c in enumerate(columns) if i not in fields.values() and c not in ("begintime", "endtime")]
    report.update(header_sha256=hashlib.sha256(line).hexdigest(), column_count=len(columns),
                  unknown_columns=len(other), other_floor_like=sum("floor" in c or "fta" in c for c in other))
    require(report["participant_columns"]["fta"] == 4, "missing_explicit_fta")
    for tier in ("backchannel", "repair", "tcu"):
        require(report["participant_columns"][tier] == 4, "missing_required_tier")
    require("begintime" in columns and "endtime" in columns, "time_schema")
    return delimiter, len(columns), columns.index("begintime"), columns.index("endtime"), fields


def count_session(stream, layout, totals):
    delimiter, width, begin, end, fields = layout
    spans = defaultdict(dict)
    for row in csv.reader(stream, delimiter=delimiter, strict=True):
        require(len(row) == width, "row_width")
        totals["rows"] += 1
        start, stop = Decimal(row[begin]), Decimal(row[end])
        require(start.is_finite() and stop.is_finite() and 0 <= start < stop, "invalid_time")
        for (person, tier), column in fields.items():
            value = row[column].strip()
            if value:
                entry = spans[start, stop, person]
                require(tier not in entry, "ambiguous_span")
                entry[tier] = value
    active = []
    bins = defaultdict(Counter)
    for (start, stop, person), entry in sorted(spans.items()):
        attempt = entry.get("fta")
        feedback = "backchannel" in entry
        totals["tcu"] += int("tcu" in entry)
        require(attempt in (None, "0", "1") and not (feedback and attempt is not None), "ambiguous_action")
        active = [unit for unit in active if unit[1] > start]
        holders = {p for a, _, p in active if a < start and p != person}
        if "tcu" in entry and not feedback and "repair" not in entry and "parallel" not in entry:
            active.append((start, stop, person))
        if not feedback and attempt is None:
            continue
        require("tcu" in entry, "unlinked_tier")
        action = "feedback" if feedback else f"fta_{attempt}"
        totals[action] += 1
        if "repair" in entry or "parallel" in entry:
            totals["repair_or_parallel"] += 1
        elif len(holders) != 1:
            totals["no_unique_holder"] += 1
        else:
            totals[f"overlap_{action}"] += 1
            key = person, next(iter(holders)), int((stop - start) // Decimal("0.08"))
            label = "keep" if feedback else "yield"
            bins["structural", key][label] += 1
            if entry.get("words"):
                words = " ".join(entry["words"].casefold().split())
                bins["lexical", key, words][label] += 1
                totals["overlap_with_words"] += 1
    for key, counts in bins.items():
        totals[f"{key[0]}_pair_ceiling"] += min(counts["keep"], counts["yield"])


def census(payload, source, report):
    require(len(payload) == source["bytes"] <= source["max_bytes"], "archive_size")
    require(hashlib.md5(payload, usedforsecurity=False).hexdigest() == source["md5"], "archive_digest")
    report.update(md5_verified=True, training_headers=0, training_files_scanned=0)
    totals = Counter(rows=0)
    report["counts"] = totals
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = training_members(archive, source["max_inflated_bytes"])
        report["separable_training_files"] = len(members)
        header = None
        for member in members:
            with archive.open(member) as raw:
                current = raw.readline(8193)
                report["training_headers"] += 1
                if header is None:
                    header = current
                    layout = schema(header, report)
                else:
                    require(current == header, "heterogeneous_header")
                with io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
                    count_session(stream, layout, totals)
            report["training_files_scanned"] += 1
    require(totals["fta_1"] + totals["fta_0"] > 0, "no_marked_attempts")
    report["has_transcript_tiers"] = report["participant_columns"]["words"] == 4


def checks():
    sys.path.insert(0, str(ROOT / "tests"))
    suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_gamma")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    require(result.testsRun > 0 and result.wasSuccessful() and not result.skipped, "synthetic_checks")
    return result.testsRun


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--freeze", required=True)
    args = parser.parse_args()
    require(file_hash(PROTOCOL) == args.protocol and re.fullmatch(r"[0-9a-f]{40}", args.freeze), "registration")
    plan = read(PROTOCOL)
    limits = plan["limits"]
    start = time.monotonic()
    guard = Monitor(limits)
    require(datetime.fromisoformat(limits["start_utc"]).timestamp() <= time.time() < guard.stop, "slot")
    guard.stop = min(guard.stop, time.time() + limits["seconds"] - 2)
    require(PRIVATE.resolve() == PRIVATE, "private_directory")
    PRIVATE.mkdir(exist_ok=False, parents=True, mode=0o700)
    report = dict(study=plan["study"], started=timestamp(), protocol_sha256=args.protocol, freeze=args.freeze,
                  stage="stability", guard=guard.log, archive={}, ok=False)
    try:
        with guard:
            initial_swap = guard.low
            since = time.monotonic()
            while time.monotonic() - since < limits["stable_seconds"]:
                signal.pause()
                guard.check(launch=True)
                require(guard.low == initial_swap, "unstable_swap")
            report["stable_seconds"] = round(time.monotonic() - since, 3)
            report["stage"] = "synthetic"
            for path, expected in plan["sha256"].items():
                require(file_hash(ROOT / path) == expected, "code_pin")
            report["passed"] = checks()
            guard.check(launch=True)
            report["stage"] = "download"
            source = plan["archive"]
            payload = get(source["url"], source["max_bytes"], guard, report["archive"])
            report["stage"] = "census"
            census(payload, source, report)
            counts = report["counts"]
            report["differences_from_paper"] = {k: counts[k] - v for k, v in plan["paper_train_totals"].items()}
            require(file_hash(PROTOCOL) == args.protocol, "changed_protocol")
        report["ok"] = True
    except (Exception, Stop) as exc:
        controlled = type(exc) in (ValueError, Stop) and re.fullmatch("[a-z_]+", str(exc))
        report["failure"] = str(exc) if controlled else type(exc).__name__
    report.update(ended=timestamp(), wall_seconds=round(time.monotonic() - start, 3))
    save(PRIVATE / "receipt.json", report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
