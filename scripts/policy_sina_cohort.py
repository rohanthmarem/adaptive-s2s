from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True, slots=True)
class Take:
    record: str
    member: str
    speaker: str
    sentence: int
    style: str
    csif: str
    sicv: int


def collisions(rows, keys):
    groups = defaultdict(list)
    for row, key in zip(rows, keys, strict=True):
        if not key:
            raise ValueError("Missing P75 identity")
        groups[key].append(row)
    repeats = [group for group in groups.values() if len(group) > 1]
    return {
        "groups": len(repeats),
        "records": sum(map(len, repeats)),
        **{
            "across_" + field: sum(len({getattr(row, field) for row in g}) > 1 for g in repeats)
            for field in ("speaker", "csif", "sicv")
        },
    }


def coverage(rows):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row.speaker, row.sentence][row.style] += 1
    style_counts = Counter()
    paired_speakers = set()
    within = 0
    cells = Counter()
    style_pairs = 0
    for (speaker, _), group in groups.items():
        cells.update(group.values())
        if len(group) > 1:
            paired_speakers.add(speaker)
        within += sum(n * (n - 1) // 2 for n in group.values())
        for a, b in combinations(sorted(group), 2):
            style_counts[f"{a}_{b}"] += group[a] * group[b]
            style_pairs += 1
    return {
        "records": len(rows),
        "speakers": len({row.speaker for row in rows}),
        "speakers_with_contrasts": len(paired_speakers),
        "speaker_script_groups": len(groups),
        "groups_with_contrasts": sum(len(g) > 1 for g in groups.values()),
        "distinct_speaker_script_style_cells": sum(cells.values()),
        "cells_by_take_count": {str(n): count for n, count in sorted(cells.items())},
        "within_style_pairs": within,
        "style_pair_groups": style_pairs,
        "cross_style_pairs": sum(style_counts.values()),
        "by_style_pair": dict(style_counts),
    }


def panel(rows, reference):
    if not rows:
        raise ValueError("Empty P75 cohort")
    for row in rows:
        if (
            type(row.sentence) is not int or not 1 <= row.sentence <= reference["scripts"]
            or not isinstance(row.speaker, str) or not row.speaker.strip()
            or row.style not in reference["styles"]
            or row.csif not in reference["CSIF"]["order"]
            or type(row.sicv) is not int or row.sicv not in reference["SICV"]["order"]
        ):
            raise ValueError("Unexpected P75 field or unsupported partition mapping")
    duplicates = {
        name: collisions(rows, (getattr(row, name) for row in rows))
        for name in ("record", "member")
    }
    report = coverage(rows)
    scripts = Counter(r.sentence for r in rows)
    counts = [scripts[i] for i in range(1, reference["scripts"] + 1)]
    styles = Counter(r.style for r in rows)
    cells = reference["scripts"] * reference["speakers"] * len(reference["styles"])
    issues = []
    if any(v["groups"] for v in duplicates.values()):
        issues.append("duplicate_record_or_wave_member")
    if report["speakers"] != reference["speakers"] or len(rows) != reference["table_1_clips"]:
        issues.append("population")
    if counts != reference["utterances_section_2_3"]:
        issues.append("sentence_counts")
    if set(styles) != set(reference["styles"]) or report["cross_style_pairs"] == 0:
        issues.append("delivery_coverage")
    splits = {}
    for family in ("CSIF", "SICV"):
        expected = reference[family]
        summary = []
        speakers = set()
        overlap = set()
        for name in expected["order"]:
            part = [r for r in rows if getattr(r, family.lower()) == name]
            people = {r.speaker for r in part}
            overlap.update(speakers & people)
            speakers.update(people)
            summary.append(coverage(part))
        if overlap:
            issues.append(family + "_speaker_overlap")
        if [s["records"] for s in summary] != expected["clips"]:
            issues.append(family + "_record_counts")
        if [s["speakers"] for s in summary] != expected["speakers"]:
            issues.append(family + "_speaker_counts")
        splits[family] = {
            "order": expected["order"],
            "overlapping_speakers": len(overlap),
            "partitions": summary,
        }
    return {
        "all": report,
        "scripts": counts,
        "styles": dict(styles),
        "empty_design_cells": cells - report["distinct_speaker_script_style_cells"],
        "extra_distinct_takes": len(rows) - report["distinct_speaker_script_style_cells"],
        "duplicate_keys": duplicates,
        "splits": splits,
        "issues": issues,
    }
