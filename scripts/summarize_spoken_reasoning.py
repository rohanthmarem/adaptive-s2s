from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from functools import cache
from statistics import median

from benchmark_spoken_reasoning import dataset_path, load_audio, results, transcript_path, write_lines
from score_spoken_reasoning import (
    case_index, discrimination, paired, policies, policy, ratio, reliability, score, summarize, threshold,
    validate_baseline,
)
from spoken_reasoning import (
    CALIBRATION, FEATURES, HELD, NOISE, OUT, PLANNER, PROTOCOL, RATES, RESULT, ROOT, digest, encode,
    frozen, sha, write_json,
)

LOCK = OUT / "calibration.json"
NATURAL = ("spoken", "slow", "fast")
ALL = (*NATURAL, *NOISE)
SUMMARY_FIELDS = (
    "n", "strict", "swap", "flip", "undecidable", "direct", "strict_direct", "wrong", "wrong_polarity",
    "wrong_value_only", "false_trigger", "clarify", "abstain", "pairs", "both_correct", "normalized_wer",
)
POLICY_FIELDS = (
    "n", "flagged", "direct", "withheld", "strict_direct", "retained", "wrong", "unsafe", "risk",
    "clarify", "abstain", "random_wrong", "random_unsafe",
)


def subset(data, fields):
    return {k: data[k] for k in fields}


def methods():
    return {
        name: digest(ROOT / "scripts" / name)
        for name in ("score_spoken_reasoning.py", "benchmark_spoken_reasoning.py")
    }


def measured(rows):
    return [
        score(r["key"], r["heard"], voice=r["voice"], words=r["words"], condition=r["condition"])
        for r in rows
    ]


def slices(rows):
    first = [r for r in rows if r["panel"] == "first"]
    binary = [r for r in first if r["decision"] and not r["repair"]]
    return {
        "first": first,
        "first_missed": [r for r in binary if r["first_miss"]],
        "first_supported": [r for r in binary if not r["first_miss"]],
        "first_repairs": [r for r in first if r["repair"]],
        "first_negatives": [r for r in first if not r["decision"]],
        **{name: [r for r in rows if r["panel"] == name] for name in ("clocks", "swap", "quote")},
    }


def references():
    validate_baseline()
    out = {}
    for source in ("written", "expanded"):
        rows = [
            score(c.key, c.literal if source == "written" else c.spoken, condition=source)
            for c in case_index().values() if c.panel != "calibration"
        ]
        out[source] = {
            key: subset(summarize(items), SUMMARY_FIELDS) for key, items in {"all": rows, **slices(rows)}.items()
        }
    return out


@cache
def supported_keys():
    return {
        c.key for c in case_index().values()
        if c.panel != "calibration" and score(c.key, c.spoken, condition="expanded")["normal"]["strict_direct"]
    }


def supported_outcomes(rows):
    known = [r for r in rows if r["key"] in supported_keys()]
    missed = [r for r in rows if r["decision"] and not r["repair"] and r["key"] not in supported_keys()]
    return dict(
        supported=len(known), strict_correct=sum(r["normal"]["strict_direct"] for r in known),
        correct_with_changed_input=sum(r["normal"]["correct"] and not r["strict"] for r in known),
        wrong=sum(r["normal"]["wrong"] for r in known), clarify=sum(r["normal"]["clarify"] for r in known),
        abstain=sum(r["normal"]["abstain"] for r in known),
        abstain_despite_strict=sum(r["normal"]["abstain"] and r["strict"] for r in known),
        original_misses=len(missed), missed_with_strict_input=sum(r["strict"] for r in missed),
        recovered_strict=sum(r["normal"]["strict_direct"] for r in missed),
    )


def segment_contrast(raw, rows):
    changed = [
        (item, row) for item, row in zip(raw, rows, strict=True) if item["heard"] != item["segment"].strip()
    ]
    outcomes = Counter()
    for item, row in changed:
        alt = score(row["key"], item["segment"].strip(), condition=row["condition"], voice=row["voice"])
        for key in ("strict", "strict_direct", "wrong"):
            before = row[key] if key in row else row["normal"][key]
            after = alt[key] if key in alt else alt["normal"][key]
            if before != after:
                outcomes[f"{key}_{'gained' if after else 'lost'}"] += 1
    return dict(n=len(rows), different_text=len(changed), if_using_segment=dict(outcomes))


def lock_record():
    raw = results("calibration")
    rows = measured(raw)
    cuts = {feature: threshold(rows, feature) for feature in FEATURES}
    return dict(
        protocol=digest(PROTOCOL), methods=methods(), n=len(rows), dataset_sha256=digest(dataset_path("calibration")),
        asr_sha256=digest(transcript_path("calibration")), cuts=cuts,
        calibration={v: policy([r for r in rows if r["voice"] == v], cut=cuts["fact_min"]) for v in CALIBRATION},
    )


def calibrated(*, create=False):
    data = lock_record()
    if LOCK.exists():
        if data != json.loads(LOCK.read_text()):
            raise ValueError("Calibration data, criteria or cuts changed")
    elif not create:
        raise FileNotFoundError("Lock calibration before synthesizing or recognizing held examples")
    elif any((OUT / "held" / f"{stage}.json").exists() for stage in ("render", "recognize")):
        raise ValueError("Calibration must precede held model runs")
    else:
        write_json(LOCK, data)
    return data


def identity(row):
    return row["key"], row["voice"]


def matched(baseline, treatment):
    lookup = {identity(r): r for r in baseline}
    if len(lookup) != len(baseline) or len({identity(r) for r in treatment}) != len(treatment):
        raise ValueError("A condition may contain each question and voice only once")
    return [(lookup[identity(r)], r) for r in treatment]


def changes(baseline, treatment):
    pairs = matched(baseline, treatment)
    out = {"n": len(pairs)}
    for key in ("strict", "flip", "direct", "strict_direct", "wrong"):
        def value(row):
            return row[key] if key in row else row["normal"][key]

        gains = sum(not value(a) and value(b) for a, b in pairs)
        losses = sum(value(a) and not value(b) for a, b in pairs)
        out[key] = dict(gained=gains, lost=losses, delta=ratio(gains - losses, len(pairs)))
    return out


def error_type(r):
    reference = case_index()[r["key"]]
    if r["strict"]:
        return "ok"
    if r["swap"]:
        return "same_multiset_reordered"
    if len(reference.slots) != len(r["slots"]):
        return "changed_slot_count"
    if r["ordered"]:
        return "relation_only"
    if r["values"]:
        return "type_or_unit_only" if r["signals"] else "type_or_unit_and_relation"
    return "changed_value"


def waveform_summary(rows):
    natural = [r for r in rows if r["condition"] == "spoken"]
    output = {}
    for name in (*ALL, "literal"):
        items = [r for r in rows if r["condition"] == name]
        pairs = matched(natural, items)
        if name != "literal" and len(pairs) != len(natural):
            raise ValueError("Incomplete within-voice contrast")
        stats = dict(
            n=len(items), seconds=round(sum(r["duration_s"] for r in items), 3),
            peak=round(max(r["peak"] for r in items), 6),
            over_unit_samples=sum(r["over_unit"] for r in items),
            over_unit_clips=sum(r["over_unit"] > 0 for r in items),
        )
        if name in ("slow", "fast"):
            ratios = [a["samples"] / b["samples"] for a, b in pairs]
            stats.update(
                requested=RATES[name], median_rate_ratio=round(median(ratios), 6),
                expected_direction=sum((x - 1) * (RATES[name] - 1) > 0 for x in ratios),
            )
        if name in NOISE:
            if any(
                a["pcm_sha256"] != b["clean_pcm_sha256"] or a["id"] != b["clean_id"]
                or a["samples"] != b["samples"] or abs(b["measured_snr_db"] - NOISE[name]) > 1e-4
                for a, b in pairs
            ):
                raise ValueError("Noisy stimulus does not match its registered clean source")
            stats.update(max_db_error=max(abs(r["measured_snr_db"] - NOISE[name]) for r in items))
        output[name] = stats
    return output


def context_pairs(rows):
    index = {(r["voice"], r["condition"], r["key"]): r for r in rows if r["panel"] == "quote"}
    pairs = [
        (r, index[(r["voice"], r["condition"], r["key"].replace("swap-", "quote-"))])
        for r in rows if r["panel"] == "swap"
    ]
    return dict(
        n=len(pairs), both_strict=sum(a["strict"] and b["strict"] for a, b in pairs),
        positive_answer_negative_abstain=sum(a["normal"]["strict_direct"] and b["normal"]["abstain"] for a, b in pairs),
        both_strict_and_correct=sum(
            a["normal"]["strict_direct"] and b["normal"]["abstain"] and b["strict"] for a, b in pairs
        ),
        false_triggers=sum(b["normal"]["false_trigger"] for _, b in pairs),
    )


def operand_controls(rows):
    tests = [r for r in rows if r["panel"] == "swap"]
    return dict(
        n=len(tests), recovered_both_in_order=sum(r["ordered"] for r in tests),
        reversed=sum(r["swap"] for r in tests),
        collapsed_to_one_value=sum(len(r["slots"]) == 2 and r["slots"][0] == r["slots"][1] for r in tests),
        arithmetic_flips=sum(r["flip"] for r in tests), wrong_direct=sum(r["normal"]["wrong"] for r in tests),
    )


def grouped(rows):
    raw = {name: [r for r in rows if r["condition"] == name] for name in (*ALL, "literal")}
    groups = raw | {
        "spoken_matching_literal": [a for a, _ in matched(raw["spoken"], raw["literal"])],
        "three_rates": [r for r in rows if r["condition"] in NATURAL],
        "both_noise_levels": [r for r in rows if r["condition"] in NOISE],
        "all_expanded": [r for r in rows if r["condition"] in ALL],
    }
    return raw, groups


def by_condition(rows, cuts):
    raw, groups = grouped(rows)
    stats = {}
    for condition, items in groups.items():
        summary = summarize(items)
        strict_errors = Counter(error_type(r) for r in items)
        hits = sum(r["normal"]["strict_direct"] and r["decision"] and not r["repair"] for r in items)
        binary_n = sum(r["decision"] and not r["repair"] for r in items)
        stats[condition] = summary | dict(
            numeric_error_types=dict(strict_errors), binary_n=binary_n, binary_strict_rate=ratio(hits, binary_n),
            context=context_pairs(items), selected_pairs=paired(items, cut=cuts["fact_min"]),
            operands=operand_controls(items), text_to_speech=supported_outcomes(items),
            wrong_after_numeric_flip=sum(r["normal"]["wrong_polarity"] and r["flip"] for r in items),
        )
    return dict(
        conditions=stats,
        paired_vs_spoken={k: changes(raw["spoken"], v) for k, v in raw.items() if k != "spoken"},
        panels={
            name: {k: subset(summarize(v), SUMMARY_FIELDS) for k, v in slices(items).items()}
            for name, items in raw.items()
        },
        voices={
            name: {v: subset(summarize([r for r in items if r["voice"] == v]), SUMMARY_FIELDS) for v in HELD}
            for name, items in groups.items()
        },
    )


def screening(rows, cuts):
    _, groups = grouped(rows)
    extra = {"spoken", "three_rates", "both_noise_levels", "all_expanded"}
    return dict(
        gates={
            name: {k: subset(v, POLICY_FIELDS) for k, v in policies(items, cuts).items()}
            for name, items in groups.items()
        },
        discrimination={name: discrimination(items) for name, items in groups.items()},
        confidence_bins={
            name: {f: reliability(items, f) for f in FEATURES} for name, items in groups.items() if name in extra
        },
        transfer={
            name: {
                v: subset(policy([r for r in items if r["voice"] == v], cut=cuts["fact_min"]), POLICY_FIELDS)
                for v in HELD
            }
            for name, items in groups.items() if name in extra
        },
    )


def runner_info(split):
    return {role: json.loads((OUT / split / f"{role}.json").read_text()) for role in ("render", "recognize")}


def formatted(obj, depth=0):
    if not isinstance(obj, (dict, list)) or len(encode(obj)) <= 360:
        return encode(obj)
    space = "  " * depth
    if isinstance(obj, list):
        items = [formatted(v, depth + 1) for v in obj]
        start, end = "[", "]"
    else:
        items = [f"{encode(k)}: {formatted(obj[k], depth + 1)}" for k in sorted(obj)]
        start, end = "{", "}"
    return start + "\n" + ",\n".join(space + "  " + item for item in items) + "\n" + space + end


def summarize_run(*, verify=False):
    stimulus = frozen()
    lock = calibrated()
    if runner_info("calibration") != runner_info("held"):
        raise ValueError("Different models or libraries between calibration and held data")
    raw = results("held")
    if len(raw) + lock["n"] != len(stimulus):
        raise ValueError("Missing or duplicate examples")
    if verify:
        for r in raw + results("calibration"):
            load_audio(r)
    rows = measured(raw)
    report = dict(
        schema=1, synthetic=True, humans=0, training=False, endpoint="whole_file", fallback_model=False,
        planner=PLANNER, calibration=lock, threshold_lock_sha256=digest(LOCK), runtime=runner_info("held"),
        counts=dict(total=len(stimulus), held=len(raw), calibration=lock["n"]),
        reference=references(), audio=waveform_summary(raw), **by_condition(rows, lock["cuts"]),
        live_join_vs_whisper_segment=segment_contrast(raw, rows),
        **screening(rows, lock["cuts"]),
        held_sha256=dict(
            pcm=sha(encode([(r["id"], r["pcm_sha256"]) for r in raw]).encode()),
            words=sha(encode([(r["id"], r["heard"], r["words"]) for r in raw]).encode()),
        ),
    )
    observations = OUT / "observations.jsonl"
    details = (r | {"measurement": m} for r, m in zip(raw, rows, strict=True))
    if verify:
        if report != json.loads(RESULT.read_text()):
            raise ValueError("Aggregate no longer reproduces")
        expected = hashlib.sha256()
        for detail in details:
            expected.update((encode(detail) + "\n").encode())
        if digest(observations) != expected.hexdigest():
            raise ValueError("Local observations no longer reproduce")
    else:
        write_lines(observations, details)
        temp = RESULT.with_suffix(".part")
        temp.write_text(formatted(report) + "\n")
        temp.replace(RESULT)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate the released planner, lock thresholds and score synthetic speech")
    parser.add_argument("stage", choices=("text", "calibrate", "summarize", "verify"))
    stage = parser.parse_args().stage
    if stage == "text":
        frozen()
        print(encode({name: row["all"] for name, row in references().items()}))
    elif stage == "calibrate":
        validate_baseline()
        print(encode(calibrated(create=True)))
    else:
        report = summarize_run(verify=stage == "verify")
        print(RESULT, digest(RESULT))
        for name in ("spoken", "slow", "fast", "noise8", "noise0", "literal"):
            print(name, encode(subset(report["conditions"][name], SUMMARY_FIELDS)))
