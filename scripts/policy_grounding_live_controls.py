from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from benchmark_policy_grounding import CASES, DEST, PROTOCOL, digest, trials
from policy_cases import cached_cases, phase5_cases, planner_compounds, planner_controls

from inkling_duplex.llm import Turn
from inkling_duplex.policy_grounding_live import engine_lookup


def cohort(inputs, predict):
    counts = defaultdict(int)
    n = 0
    for text, prior in inputs:
        history = tuple(Turn(*turn) for turn in prior)
        for arm, flag in predict(text, history).items():
            counts[arm] += int(flag)
        counts["verified_prefix"] += int(bool(engine_lookup(text, history, verified_prefix=tuple(prior))))
        n += 1
    return {"n": n, "forced": dict(counts)}


def controls(predict):
    protocol = json.loads(PROTOCOL.read_text())
    archive = json.loads((DEST / "grounding_controls.json").read_text())
    audit = json.loads(CASES.read_text())["audit"]
    panels = defaultdict(list)
    for trial in trials(audit, protocol):
        if trial.variant == "assistant_supplied":
            group = "authored_assistant_fact"
        elif trial.missing:
            group = "authored_absent"
        else:
            group = "authored_other"
        panels[group].append((trial.text, trial.history))
    for tag, (path, sha) in protocol["legacy"].items():
        if digest(path) != sha:
            raise ValueError("Decoder archive changed")
        cases, _ = cached_cases(Path(path))
        for case in cases:
            group = "absent" if case.check == "unavailable" else "other"
            panels[f"phase4_{tag}_{group}"].append((case.text, case.history))
    for case in phase5_cases(Path("out/causal_prosody_v4"))[0]:
        group = "absent" if case.check == "unavailable" else "other"
        panels[f"phase5_{group}"].append((case.text, case.history))
    for case in (*planner_controls(), *planner_compounds()):
        if case.check == "unavailable":
            group = "planner_absent"
        elif case.group_id.endswith("_known"):
            group = "planner_assistant_fact"
            panels["planner_same_fact_by_user"].append(
                (case.text, tuple(("user", text) for _, text in case.history))
            )
        else:
            group = "planner_other"
        panels[group].append((case.text, case.history))
    for label, path in (
        ("ami_elicitation", Path("out/policy/checks/frozen/scene_function.jsonl")),
        ("sbc_whisper", Path("out/policy/checks/live/accepted.jsonl")),
    ):
        if digest(path) != archive[label]["source_sha256"]:
            raise ValueError("Speech text changed")
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if label != "ami_elicitation" or row["target"]:
                panels[label].append((row["text"], ()))
    return {name: cohort(rows, predict) for name, rows in panels.items()}
