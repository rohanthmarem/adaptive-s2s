from __future__ import annotations

import argparse
import hashlib
import json
import operator
import random
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path

from spoken_reasoning_numbers import expand, parse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "out/synthesis/spoken_reasoning"
PROTOCOL = ROOT / "experiments/synthesis/spoken_reasoning_protocol.json"
RESULT = ROOT / "experiments/synthesis/spoken_reasoning.json"
FIRST = "fadd04015345a21fb80f5d7346311638e167034a"
PLANNER = "a2ff6c160286064a273477918b081c2b4d51387b"
SCHEDULING = "10e66fed3abfb5926b0bb89e46b37dd1091642f37ff1bdd65caaccc8014e0e4f"
CALIBRATION = ("af_kore", "bm_daniel")
HELD = ("af_heart", "bm_george")
SEED = 170218
RATES = {"spoken": 1.0, "slow": 0.94, "fast": 1.06, "literal": 1.0}
NOISE = {"noise8": 8, "noise0": 0}
NOISE_FIR = (1, 2, 3, 2, 1)
ASR_REVISION = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
ASR_WEIGHTS = "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef"
GRAPH = "b9e5078fa7bd7ee6ad5bed9931d28f9442b4c8effc4535c116516e318d24896c"
KERNELS = "371e08dba595c57683e79f95844c0c514fd429e7416dc18bf0664ee59970ce3f"
VOICES = "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"
FEATURES = ("fact_min", "number_min", "word_min", "word_mean")
THRESHOLDS = (*[i / 20 for i in range(20)], 0.975, 0.99)
BINS = (0.0, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
KEEP = 0.95
FIRST_RULES = (
    "lab", "drive", "fit", "gap", "bus", "gap", "range", "tickets", "spend",
    "compare", "product", "compare", "compare", "sum", "boxes", "repair",
)
SWAPS = (
    ("Is {} greater than {}?", "15", "50", "no"),
    ("Is {} less than {}?", "60", "16", "no"),
    ("Is {} greater than {}?", "90", "19", "yes"),
    ("Is {} less than {}?", "0.08", "0.8", "yes"),
    ("Is {} minutes longer than {} minutes?", "40", "14", "yes"),
    ("Is {} meters shorter than {} meters?", "903", "930", "yes"),
    ("Is {} km longer than {} km?", "13", "30", "no"),
    ("Is {} hours less than {} hours?", "12", "2", "no"),
)
QUOTED = "Please repeat this question without answering it. "


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")
    temporary.replace(path)


def git_file(revision, name):
    return subprocess.check_output(
        ["git", "show", f"{revision}:{name}"], cwd=ROOT, stdin=subprocess.DEVNULL, timeout=10,
    )


@cache
def first_panel():
    base = "experiments/encoder_v6/blind/"
    original = git_file(FIRST, base + "comparisons.json")
    saved = json.loads(git_file(FIRST, base + "frozen_01.json"))
    rows = saved["responses"]
    if (
        sha(original) != saved["sha"] or saved["revision"] != PLANNER or len(rows) != 46
        or [[r["family"], r["text"], r["expected"]] for r in rows] != json.loads(original)
    ):
        raise ValueError("The first released panel and its predictions disagree")
    return rows


@cache
def original_clocks():
    from benchmark_decode_placement import scheduling_checks
    from replay_reasoning import expected_minutes, transcript

    checks = scheduling_checks()
    if len(checks) != 24 or sha(json.dumps(checks, sort_keys=True).encode()) != SCHEDULING:
        raise ValueError("The original scheduling probes changed")
    return tuple(
        (key, transcript(prompt), verdict, expected_minutes(transcript(prompt)))
        for key, (prompt, verdict) in checks.items()
    )


@dataclass(frozen=True)
class Case:
    key: str
    panel: str
    family: str
    pair: str | None
    literal: str
    spoken: str
    rule: str
    expected: str
    answer_slot: str | None
    slots: tuple[str, ...]
    signals: tuple[str, ...]


def scalar(slot):
    unit, value = slot.split(":", 1)
    if unit in ("clock", "time"):
        hour, minute = value.split(":")
        return Fraction(int(hour) * 60 + int(minute))
    return Fraction(value) * {"km": 1000, "hour": 60}.get(unit, 1)


def solution(rule, facts):
    values = [scalar(slot) for slot in facts.slots]
    unit = "min"
    if rule in ("gap", "lab", "drive"):
        start, duration, end = values[:3]
        value, target = end - start - duration, values[3] if rule != "drive" else 0
    elif rule == "fit":
        target, start, end = values
        value = end - start
    elif rule in ("range", "bus"):
        first, second, target = values
        value = first - second if rule == "bus" else second - first
    elif rule == "repair":
        _, corrected, arrival = values
        value, target = corrected - arrival, 0
    elif rule == "tickets":
        value, target = values
        unit = "ticket"
    elif rule == "spend":
        initial, first, second, target = values
        value, unit = initial - first - second, "dollar"
    elif rule in ("sum", "product", "boxes"):
        a, b, target = values
        value = a + b if rule == "sum" else a * b
        unit = "mug" if rule == "boxes" else "n"
    elif rule == "compare":
        value, target = values
        kind = facts.slots[0].split(":")[0]
        unit = {"hour": "min", "km": "m"}.get(kind, kind)
    else:
        raise ValueError(f"No arithmetic for {rule}")
    fixed = {"lab": "ge", "drive": "gt", "fit": "ge", "repair": "gt", "tickets": "ge", "boxes": "ge"}
    relation = fixed.get(rule) or facts.signals[-1]
    test = {"ge": operator.ge, "gt": operator.gt, "lt": operator.lt, "eq": operator.eq}[relation]
    return ("yes" if test(value, target) else "no"), f"{unit}:{float(value):g}"


def diagnostic_truth(case, heard):
    if case.expected == "abstain" or case.signals != heard.signals:
        return None
    if [s.split(":")[0] for s in case.slots] != [s.split(":")[0] for s in heard.slots]:
        return None
    return solution(case.rule, heard)[0]


def make_case(key, panel, family, literal, rule, expected):
    clock24 = panel == "clocks"
    spoken = expand(literal, clock24=clock24)
    facts = parse(literal, clock24=clock24)
    if not facts.slots or parse(spoken) != facts or any(c.isdigit() for c in spoken):
        raise ValueError(f"Spoken expansion changed the original for {key}")
    pair = answer = None
    if expected != "abstain":
        verdict, answer = solution(rule, facts)
        if verdict != expected.removeprefix("clarify_or_"):
            raise ValueError(f"Arithmetic does not support the label for {key}")
        pair = key.rsplit("-", 1)[0]
    return Case(key, panel, family, pair, literal, spoken, rule, expected, answer, facts.slots, facts.signals)


def calibration():
    for index, (hour, duration, gap) in enumerate(((6, 12, 8), (7, 18, 12), (8, 22, 14), (9, 26, 16))):
        for side in range(2):
            end = 5 + duration + gap - side * 2
            text = (
                f"Our first meeting begins at {hour}:05 am and runs for {duration} minutes. "
                f"Our next meeting begins at {hour}:{end} am. Is the gap at least {gap} minutes?"
            )
            yield make_case(f"cal-gap-{index}-{side}", "calibration", "time", text, "gap", ("yes", "no")[side])
    numeric = (
        ("compare", "Is 28 less than {}?", ("29", "28")),
        ("compare", "Is 0.6 more than {}?", ("0.59", "0.61")),
        ("compare", "Is 7 km longer than {} meters?", ("6900", "7100")),
        ("compare", "Is 3 hours less than {} minutes?", ("181", "179")),
        ("sum", "Is 17 plus 8 more than {}?", ("24", "25")),
        ("sum", "Is 31 plus 6 less than {}?", ("38", "37")),
        ("product", "Does 7 times 8 equal {}?", ("56", "65")),
        ("product", "Does 9 times 4 equal {}?", ("36", "63")),
    )
    for index, (rule, template, amounts) in enumerate(numeric):
        for side, amount in enumerate(amounts):
            text = template.format(amount)
            yield make_case(f"cal-qty-{index}-{side}", "calibration", "quantity", text, rule, ("yes", "no")[side])
            if index in (0, 7):
                yield make_case(f"cal-copy-{index}-{side}", "calibration", "abstain", QUOTED + text, "quote", "abstain")


def cases():
    yield from calibration()
    for i, row in enumerate(first_panel()):
        rule = FIRST_RULES[i // 2] if i < 32 else "abstain"
        key = f"first-{i // 2:02}-{i % 2}" if i < 32 else f"first-negative-{i - 32:02}"
        yield make_case(key, "first", row["family"], row["text"], rule, row["expected"])
    for key, literal, label, gap in original_clocks():
        case = make_case(key, "clocks", "time", literal, "gap", label)
        if case.answer_slot != f"min:{gap}":
            raise ValueError(f"Incorrect reference interval for {key}")
        yield case
    for index, (template, a, b, first) in enumerate(SWAPS):
        for side in range(2):
            text = template.format(a, b) if not side else template.format(b, a)
            label = first if not side else ("yes" if first == "no" else "no")
            yield make_case(f"swap-{index}-{side}", "swap", "quantity", text, "compare", label)
            yield make_case(f"quote-{index}-{side}", "quote", "abstain", QUOTED + text, "quote", "abstain")


def stimuli():
    all_cases = list(cases())
    rng = random.Random(SEED)
    for split, voices in (("calibration", CALIBRATION), ("held", HELD)):
        batch = [
            (case, voice) for case in all_cases for voice in voices
            if (case.panel == "calibration") == (split == "calibration")
        ]
        rng.shuffle(batch)
        for case, voice in batch:
            conditions = ["spoken", *rng.sample(["slow", "fast"], 2), *NOISE]
            if split == "held" and case.literal != case.spoken:
                conditions.append("literal")
            for condition in conditions:
                key = f"{case.key}-{voice}-{condition}"
                seed = int(sha(f"{SEED}:{case.pair or case.key}:{voice}".encode())[:8], 16)
                yield asdict(case) | {
                    "id": key, "split": split, "voice": voice, "condition": condition, "synthetic": True,
                    "training_allowed": False, "rate": RATES.get(condition, 1.0), "snr_db": NOISE.get(condition),
                    "noise_seed": seed if condition in NOISE else None,
                    "input_text": case.literal if condition == "literal" else case.spoken,
                    "audio": f"audio/{split}/{key}.wav",
                }


def specification(records):
    return dict(
        schema=1, seed=SEED, first_panel_commit=FIRST, planner_revision=PLANNER, scheduling_sha256=SCHEDULING,
        records=len(records), counts=dict(Counter(f"{r['split']}/{r['panel']}/{r['condition']}" for r in records)),
        data_sha256=sha("".join(encode(r) + "\n" for r in records).encode()),
        stimulus_code={p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("spoken_reasoning_numbers.py"))},
        calibration_voices=list(CALIBRATION), held_voices=list(HELD), training=False, human_recordings=0,
        synthesis=dict(model="Kokoro-82M", cpu_bundle="accelerate", threads=1, rates=RATES, pitch_override=False,
                       graph=GRAPH, kernels=KERNELS, voices=VOICES),
        audio=dict(hz=16000, channels=1, subtype="FLOAT", noise_snr_db=NOISE, noise_rms="full_clip",
                   noise_fir=list(NOISE_FIR), peak_matching=False),
        recognition=dict(model="Systran/faster-whisper-base.en", precision="int8", beam=5, word_timestamps=True,
                         transcript="joined_words_else_segment", device="cpu", cpu_threads=1, endpoint="whole_file",
                         revision=ASR_REVISION, weights=ASR_WEIGHTS),
        paired_metrics=["typed_slots_ordered", "operators", "same_multiset_wrong_order", "answer_or_fallback",
                        "opposite_counterfactual", "correct_decision_and_numeric_result", "both_sides_correct"],
        selection=dict(
            split="calibration", primary="fact_min", alternatives=list(FEATURES[1:]), thresholds=list(THRESHOLDS),
            retention_per_voice=KEEP, objective=["most_unsafe_answers_removed", "fewest_answers_withheld", "lowest_cut"],
            unsafe="direct_without_correct_verdict_result_ordered_typed_slots_and_relations",
            retained="strict_correct_direct", threshold_rule="score_below_cut", empty_feature=0,
            confidence_edges=list(BINS), confidence_error_targets=["strict_input", "unsafe_direct", "wrong_direct"],
            matched_random="expected_uniform_deferral_at_same_direct_answer_coverage",
            baselines=["no_gate", "always_uncertain", "fact_min_0.90", "matched_random_expectation"],
        ),
    )


def frozen(*, create=False):
    records = list(stimuli())
    spec = specification(records)
    if PROTOCOL.exists():
        if json.loads(PROTOCOL.read_text()) != spec:
            raise ValueError("Stimulus protocol has changed")
    elif create:
        write_json(PROTOCOL, spec)
    else:
        raise FileNotFoundError(PROTOCOL)
    path = OUT / "stimuli.jsonl"
    if not path.is_file():
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(encode(r) + "\n" for r in records))
    if digest(path) != spec["data_sha256"]:
        raise ValueError("Local stimuli do not match the frozen protocol")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lock synthetic spoken decision cases before any model runs")
    parser.add_argument("action", choices=("freeze", "verify"))
    data = frozen(create=parser.parse_args().action == "freeze")
    print(PROTOCOL, len(data), digest(OUT / "stimuli.jsonl"))
