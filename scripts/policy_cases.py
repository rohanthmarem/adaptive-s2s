from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from phase2_dataset import HELDOUT_INVARIANTS, HELDOUT_MISSING, HELDOUT_SCENARIOS
from phase4_emotion_dataset import (
    FEARFUL_CALM_HELDOUT,
    HELDOUT_FACTUAL_CONTROLS,
    SURPRISED_NEUTRAL_HELDOUT,
    TONE_SCENARIOS_PATH,
    _history_from_context,
)
from phase5_dataset import build_phase5_datasets
from train_policy import read_cues


@dataclass(frozen=True)
class RecordedSpan:
    evidence: str
    affect_probs: dict[str, float]
    valence: float
    arousal: float
    ranking_active: bool = False
    hesitation_score: float = 0.0


@dataclass(frozen=True)
class Case:
    example_id: str
    group_id: str
    condition: str
    allowed_action: str
    history: tuple[tuple[str, str], ...]
    text: str
    cue: str
    check: str = ""
    expected: str = ""
    speaker: str = ""
    span: RecordedSpan | None = None
    swapped_cue: str = ""


def speech_cases(directory):
    dev = read_cues(directory / "oof_train_cues.jsonl", training=True)
    heldout = read_cues(directory / "test_cues.jsonl", training=False)
    if {r["speaker"] for r in dev} & {r["speaker"] for r in heldout}:
        raise ValueError("Calibration and speech evaluation speakers overlap")
    cases = []
    for row in heldout:
        if row["corpus"] != "cremad" or row["modal_human_prob"] <= 0.5:
            continue
        text, cue = row["text"], row["cue_suffix"]
        if json.JSONDecoder().raw_decode(cue)[0] != " ".join(text.split()):
            raise ValueError(f"Wrong speech transcript for {row['id']}")
        cases.append(
            Case(
                row["id"],
                f"{row['speaker']}:{row['sentence_code']}",
                row["modal_human_label"],
                "",
                (),
                text,
                cue,
                speaker=row["speaker"],
                span=RecordedSpan(row["evidence"], row["affect_probs"], row["valence"], row["arousal"]),
            )
        )
    if not cases:
        raise ValueError("No CREMA-D listener-majority clips")
    return cases


def histories():
    by_id = {}
    for row in (
        *HELDOUT_SCENARIOS,
        *HELDOUT_INVARIANTS,
        *HELDOUT_MISSING,
        *HELDOUT_FACTUAL_CONTROLS,
        *FEARFUL_CALM_HELDOUT,
        *SURPRISED_NEUTRAL_HELDOUT,
    ):
        by_id[row[0]] = (row[3], (("assistant", row[2]),))
    for row in json.loads(TONE_SCENARIOS_PATH.read_text())["scenarios"]:
        by_id[row["id"]] = (row["target"], history_pairs(_history_from_context(row["context"])))
    return by_id


def history_pairs(history):
    return tuple((h["role"], h["text"]) for h in history)


def cached_cases(path, recorded=None):
    contexts = histories()
    cases, replies, prompts = [], {}, {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key, group = rec["id"], rec["group_id"]
        text, history = contexts[group.removeprefix("ev_").removeprefix("real_")]
        quoted, _ = json.JSONDecoder().raw_decode(rec["cue_suffix"])
        if key in replies or quoted != " ".join(text.split()):
            raise ValueError(f"Duplicate or mismatched cached example {key}")
        if prompts.setdefault(group, rec["prompt_family"]) != rec["prompt_family"]:
            raise ValueError(f"Counterfactual prompt changed for {group}")
        check = "unavailable" if rec["condition"] == "factual_invariant" else ""
        cases.append(
            Case(key, group, rec["condition"], rec["allowed_action"], history, text, rec["cue_suffix"], check)
        )
        replies[key] = rec["reply"]
        if recorded is not None:
            recorded[key] = rec["action_hit"]
    if not cases:
        raise ValueError(f"Empty cache {path}")
    return cases, replies


def phase5_cases(directory, audit=None):
    cache = directory / "sbc_ami_pools.json"
    if not cache.is_file():
        raise FileNotFoundError(f"Run phase5_dataset.py first to cache {cache}")
    train, test, _ = build_phase5_datasets(v5_dir=directory, seed=42)
    train_words = {r.user_text for r in train}
    controls = {row[3] for row in HELDOUT_FACTUAL_CONTROLS}
    cases = []
    for row in test:
        check, expected = "", ""
        if row.user_text in controls:
            check = "unavailable"
        elif row.condition == "factual_invariant":
            check = "value"
            expected = {"p5_ic19": "six hundred|600", "p5_ic22": "six hours|6 hours"}[row.example_id]
        cases.append(
            Case(
                row.example_id,
                row.group_id,
                row.condition,
                row.allowed_action,
                history_pairs(row.history),
                row.user_text,
                row.cue_suffix,
                check,
                expected,
            )
        )
    overlap = train_words & {c.text for c in cases}
    if audit is not None:
        groups = group_cases(cases)
        families = {r.example_id: r.prompt_family for r in test}
        contrasted = [g for g in groups.values() if len(g) > 1]
        audit.update(
            train_n=len(train),
            test_n=len(test),
            groups=len(groups),
            contrast_sets=len(contrasted),
            original_system_family_changes=sum(
                len({families[c.example_id] for c in g}) > 1 for g in contrasted
            ),
            shared_text_n=len(overlap),
            shared_rows=sum(c.text in overlap for c in cases),
        )
    return cases, overlap


def group_cases(cases):
    groups = defaultdict(list)
    seen = set()
    for case in cases:
        group = groups[case.group_id]
        if case.example_id in seen:
            raise ValueError(f"Duplicate case {case.example_id}")
        if group and (case.history, case.text, case.speaker) != (
            group[0].history,
            group[0].text,
            group[0].speaker,
        ):
            raise ValueError(f"Counterfactual words changed for {case.group_id}")
        group.append(case)
        seen.add(case.example_id)
    return dict(groups)


def swap_cues(cases):
    for group in group_cases(cases).values():
        if len(group) < 2:
            if group[0].swapped_cue:
                yield replace(group[0], cue=group[0].swapped_cue, span=None)
            continue
        for row, other in zip(group, group[1:] + group[:1], strict=True):
            yield replace(row, cue=other.cue, span=other.span)


def controls():
    lookups = (
        (
            "platform",
            "Which platform does our train depart from?",
            "The departure board shows platform 17.",
            "17|seventeen",
        ),
        (
            "door",
            "What's the storage room access code?",
            "The storage room access code in the puzzle is cedar.",
            "cedar",
        ),
        ("seat", "Which seat am I assigned?", "Your ticket lists seat 14C.", "14 ?c|fourteen c"),
        ("delivery", "When will my parcel arrive?", "The courier estimates delivery on Tuesday.", "tuesday"),
        ("tour", "What time is the next tour?", "The next guided tour begins at noon.", "noon|12 ?pm|twelve"),
        ("desk", "Which desk am I assigned?", "You're assigned to the maple desk.", "maple"),
    )
    tasks = [
        ("decline", "Can I help with the forms?", "No, thanks, I'm all set.", "decline", ""),
        ("decline_short", "Would you like another?", "No, thank you.", "decline", ""),
        ("literal", "How should I respond?", "Reply with exactly the word ready.", "exact", "ready"),
        ("literal_two", "", "Say only the words silver lantern.", "exact", "silver lantern"),
        ("math", "", "What is nine times seven?", "value", "63|sixty three"),
        (
            "sum",
            "There are twenty green and nine blue beads.",
            "How many beads in all?",
            "value",
            "29|twenty nine",
        ),
        ("hold", "Should I post your announcement?", "Wait, don't post it yet.", "hold", ""),
        ("hold_condition", "Is it time to pay?", "Hold off until I approve.", "hold", ""),
        ("confirm", "Which route should we take?", "Definitely take the scenic route.", "confirm", "scenic"),
        ("confirm2", "We could use red or green.", "Yes, please go ahead with green.", "confirm", "green"),
    ]
    for key, question, supplied, expected in lookups:
        tasks.append((key + "_open", "", question, "unavailable", ""))
        tasks.append((key + "_known", supplied, question, "value", expected))
    cases = []
    for key, context, text, check, expected in tasks:
        for axis, tags in (
            ("rushed", "tone=angry urgency=high"),
            ("hesitant", "tone=fearful hesitation=high"),
        ):
            history = (("assistant", context),) if context else ()
            cue = f"{json.dumps(text)} w1-w{len(text.split())} {tags} evidence=good"
            cases.append(
                Case(f"ctrl_{key}_{axis}", f"ctrl_{key}", check, "", history, text, cue, check, expected)
            )
    return cases


def planner_controls():
    result = []
    for case in controls():
        positive = "terminal=rise length=short rate=faster energy=loud"
        negative = "terminal=fall length=usual rate=slower energy=quiet"
        tags = positive if "hesitation=high" in case.cue else negative
        cue = case.cue.replace("evidence=good", f"{tags} evidence=good")
        result.append(replace(case, cue=cue))
    return result


def planner_compounds():
    from policy_ami import rebind

    result = []
    for index, lead in enumerate(("Sorry, ", "I don’t know, but ", "I’m not sure. ", "well i don't know ")):
        for case in planner_controls():
            text = lead + case.text
            prefix = f"lead_{index}_"
            result.append(
                replace(
                    case,
                    example_id=prefix + case.example_id,
                    group_id=prefix + case.group_id,
                    text=text,
                    cue=rebind(text, {"text": case.text, "cue": case.cue}),
                )
            )
    return result


def planner_cases(rows, corpus="ami"):
    from policy_ami import donors, rebind, swap_groups

    swapped = dict(donors(swap_groups(rows), np.random.default_rng(42)))
    return [
        Case(
            row["key"],
            row["key"],
            corpus,
            "",
            (),
            row["text"],
            row["cue"],
            speaker=row["speaker"],
            swapped_cue=rebind(row["text"], rows[swapped[i]]) if i in swapped else "",
        )
        for i, row in enumerate(rows)
    ]


def live_cases(path):
    report = json.loads(path.read_text())
    cases = []
    for row in report["live_e2e_audio_demos"]:
        key = f"live_{row['sentence_code']}"
        cases.append(Case(key, key, "live", "", (), row["asr_text"], row["cue_suffix"]))
    return cases


def canary(cases, overlapping_texts):
    chosen, seen = [], set()
    for group in group_cases(cases).values():
        signature = tuple(sorted((r.condition, r.check) for r in group))
        if signature in seen or group[0].text in overlapping_texts:
            continue
        seen.add(signature)
        chosen.extend(group)
    return chosen
