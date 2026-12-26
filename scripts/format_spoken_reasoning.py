from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from benchmark_spoken_reasoning import results, write_lines
from score_spoken_reasoning import score, summarize
from spoken_reasoning import HELD, OUT, ROOT, digest, encode, write_json
from summarize_spoken_reasoning import (
    LOCK, NATURAL, SUMMARY_FIELDS, calibrated, changes, formatted, grouped, measured, subset,
)

FROZEN = ROOT / "experiments/synthesis/spoken_reasoning_format_protocol.json"
REPORT = ROOT / "experiments/synthesis/spoken_reasoning_format.json"
ARMS = ("segment", "spacing", "clock", "grouped", "numeric")
NUMBER_GAP = re.compile(r"(?<=\d) +(?=(?:[.:]\d+|,\d{3})\b)")
PERIOD_GAP = re.compile(r"(?<![a-z])([ap]) +(\.m\.)(?![a-z])", re.I)
HYPHEN_GAP = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety) +(-(?:one|two|three|four|five|six|seven|eight|nine))\b",
    re.I,
)
CLOCK = re.compile(
    r"\b(at|from|to|until|between|and|before|after) +(0?[1-9]|1[0-2])\.([0-5]\d)(?= +[ap]\.?m\b)", re.I,
)
GROUPED = re.compile(
    r"(?<![\w.,])([1-9]\d{0,2}),(\d{3})(?= +(?:minutes?|hours?|(?:kilo)?met(?:er|re)s?|dollars?|tickets?|mugs?)\b)",
    re.I,
)


def numeric_spacing(joined, segment):
    candidate = NUMBER_GAP.sub("", joined)
    candidate = PERIOD_GAP.sub(r"\1\2", candidate)
    candidate = HYPHEN_GAP.sub(r"\1\2", candidate)
    return candidate if candidate == segment.strip() else joined


def variants(joined, segment):
    spacing = numeric_spacing(joined, segment)
    clock = grouped_amounts = numeric = spacing
    if spacing == segment.strip():
        clock = CLOCK.sub(r"\1 \2:\3", spacing)
        grouped_amounts = GROUPED.sub(r"\1\2", spacing)
        numeric = GROUPED.sub(r"\1\2", clock)
    return dict(segment=segment.strip(), spacing=spacing, clock=clock, grouped=grouped_amounts, numeric=numeric)


def protocol(*, freeze=False):
    lock = calibrated()
    specification = dict(
        schema=1, design="secondary_after_calibration_before_held_audio", calibration_sha256=digest(LOCK),
        calibration_n=lock["n"], prototype_sha256=digest(Path(__file__)), arms=list(ARMS),
        baseline="live_words_joined_by_spaces", primary="spacing", comparisons=["clock", "grouped", "numeric", "segment"],
        primary_requires="allowlisted_whitespace_removal_exactly_matching_original_whisper_segment",
        no_training=True, primary_conditions=list(NATURAL), stress=["noise8", "noise0", "literal"],
        safety_counts=["new_wrong", "new_false_trigger", "lost_strict_direct", "changed_existing_reply"],
        held_voices=list(HELD), decision_rule="leave_default_unchanged",
    )
    if FROZEN.exists():
        if json.loads(FROZEN.read_text()) != specification:
            raise ValueError("Formatting study no longer matches its preregistration")
    elif freeze:
        if (OUT / "held").exists() or (OUT / "dataset.jsonl").exists():
            raise ValueError("Held processing must follow preregistration")
        write_json(FROZEN, specification)
    else:
        raise FileNotFoundError(FROZEN)


def contrast(before, after):
    pairs = list(zip(before, after, strict=True))
    if any((a["key"], a["voice"], a["condition"]) != (b["key"], b["voice"], b["condition"]) for a, b in pairs):
        raise ValueError("Unpaired speech results")
    return subset(summarize(after), SUMMARY_FIELDS) | dict(
        changed=sum(a["heard"] != b["heard"] for a, b in pairs),
        new_strict_direct=sum(not a["normal"]["strict_direct"] and b["normal"]["strict_direct"] for a, b in pairs),
        lost_strict_direct=sum(a["normal"]["strict_direct"] and not b["normal"]["strict_direct"] for a, b in pairs),
        new_wrong=sum(not a["normal"]["wrong"] and b["normal"]["wrong"] for a, b in pairs),
        new_false_trigger=sum(not a["normal"]["false_trigger"] and b["normal"]["false_trigger"] for a, b in pairs),
        changed_existing_reply=sum(
            a["normal"]["action"] is not None and a["normal"]["reply"] != b["normal"]["reply"] for a, b in pairs
        ),
    )


def evaluate(raw, baseline, arm):
    return [
        score(row["key"], text, condition=row["condition"], voice=row["voice"], words=row["words"])
        if text != row["heard"] else original
        for row, original in zip(raw, baseline, strict=True)
        for text in [variants(row["heard"], row["segment"])[arm]]
    ]


def run(*, verify=False):
    protocol()
    raw = results("held")
    before = measured(raw)
    _, groups = grouped(before)
    output = dict(
        protocol_sha256=digest(FROZEN),
        baseline={key: subset(summarize(items), SUMMARY_FIELDS) for key, items in groups.items()},
        arms={},
    )
    examples = []
    for name in ARMS:
        candidate = evaluate(raw, before, name)
        _, alternatives = grouped(candidate)
        output["arms"][name] = dict(
            outcomes={key: contrast(groups[key], new) for key, new in alternatives.items()},
            natural_by_voice={
                v: contrast(
                    [r for r in groups["three_rates"] if r["voice"] == v],
                    [r for r in alternatives["three_rates"] if r["voice"] == v],
                )
                for v in HELD
            },
            nominal_delta=changes(groups["spoken"], alternatives["spoken"]),
        )
        for row, a, b in zip(raw, before, candidate, strict=True):
            if a["heard"] != b["heard"]:
                examples.append(dict(
                    id=row["id"], arm=name, before=a["heard"], after=b["heard"], segment=row["segment"],
                    expected=row["expected"], normal=a["normal"], alternative=b["normal"], path=row["path"],
                    source_status=a["strict"], corrected_status=b["strict"],
                ))
    path = OUT / "format_changes.jsonl"
    if verify:
        if output != json.loads(REPORT.read_text()) or path.read_text() != "".join(encode(e) + "\n" for e in examples):
            raise ValueError("Formatting comparison failed to reproduce")
    else:
        write_lines(path, examples)
        REPORT.write_text(formatted(output) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Contrast live word joining with same-decode punctuation preservation")
    parser.add_argument("stage", choices=("freeze", "summarize", "verify"))
    stage = parser.parse_args().stage
    if stage == "freeze":
        protocol(freeze=True)
        print(FROZEN, digest(FROZEN))
    else:
        report = run(verify=stage == "verify")
        print(REPORT, digest(REPORT))
        for name in ARMS:
            print(name, encode(report["arms"][name]["outcomes"]["three_rates"]))
