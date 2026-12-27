from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from scripts import ears_focus as study
from scripts import ears_protocol as shared
from scripts.ears_focus_data import (
    EXPECTED, GROUPS, LOCK, SEAL, WORK, digest, fingerprint, immutable, prompts, recordings, source,
)
from scripts.ears_focus_decode import ROLES
from scripts.ears_focus_recount import EFFECTS, GATES, counts, observation, recount

DESIGN = Path("experiments/ears/focus_recount_plan.json")
RESULTS = DESIGN.with_name("delivery_results.json")
REPORT = DESIGN.with_name("focus_recount.json")
CALIBRATION = Path("experiments/encoder_v6/gamma232_focus.json")


def design():
    code = (Path("scripts/ears_focus_recount") / "__init__.py", Path("scripts/ears_focus_recount") / "__main__.py",
            Path("src/adaptive_s2s/focus_cue.py"))
    return {
        "analysis": "posthoc_frozen_choices",
        "input": {str(p): digest(p) for p in (*code, LOCK, SEAL, CALIBRATION, shared.PLAN_FILE)},
        "roles": ROLES, "comparisons": EFFECTS, "ci": shared.PLAN["ci"],
        "cluster": "connected_source_audio_components_within_original_600_restricted_to_mask",
        "primary": "sealed_choices_including_every_original_imputation",
        "sensitivity": "replace_fallback_with_reciprocal_option_count",
        "pair_complete": ["both_exact", "both_approximate", "transferred"],
        "stress_complete": ["all_exact", "all_approximate"],
        "gates": GATES, "gate_rule": "minimum_top_two_gap_strictly_above_cut_on_complete_nonfallback_arms",
        "denominators": "all_arms_on_same_mask_including_fallbacks",
        "ceilings": "arithmetic_only_neither_oracle_accuracy_nor_causal_attribution",
        "live_policy": False, "score_selection": False,
    }


def verify_release(commit):
    if not re.fullmatch("[0-9a-f]{7,40}", commit):
        raise ValueError("Pass a published result commit")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "origin/main"], check=True,
                   stdin=subprocess.DEVNULL, timeout=5)
    for path in (RESULTS, shared.SEAL, shared.PLAN_FILE, LOCK, SEAL):
        frozen = subprocess.check_output(["git", "show", f"{commit}:{path}"], stdin=subprocess.DEVNULL, timeout=5)
        if path.read_bytes() != frozen:
            raise ValueError(f"Working file differs from release for {path}")


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=shared.unique)


def verified_trials(rows):
    results = load(RESULTS)
    lock, receipt = load(SEAL), load(shared.SEAL)
    checks = (
        receipt["protocol"] == digest(shared.PLAN_FILE), receipt["reader"] == digest(Path("scripts/ears_protocol.py")),
        receipt["scorer"] == digest(Path("scripts/ears_results.py")), results["lock"] == digest(shared.SEAL),
        lock["plan"] == digest(LOCK), lock["summary"] == digest(WORK / "summary.json"),
        LOCK.read_bytes() == study.pretty(study.plan(rows)), lock["rows"] == len(rows) == 600,
        receipt["parts"]["focus"] == {"rows": len(rows), "sha256": lock["sha256"]},
        load(CALIBRATION)["calibration"]["deploy_cuts"] == GATES,
    )
    if not all(checks):
        raise ValueError("Incompatible reader, score, scope, model calibration or prediction seal")
    verified, choices = shared.part(WORK, rows, ROLES)
    if verified != receipt["parts"]["focus"]:
        raise ValueError("Choices differ from shared lock")
    source_rows = []
    for q, blobs in recordings(rows):
        clips = tuple(hashlib.sha256(b).hexdigest() for b in blobs)
        source_rows.append(shared.Trial(q.dataset, q.row, q.task, q.question, q.options, clips))
    if [q.key for q in source_rows] != [q.key for q in rows]:
        raise ValueError("Source ordering changed")
    stamps, data = [], []
    for i, q in enumerate(rows):
        heard, projected, decoded = (study.read(stage, q, lock["plan"]) for stage in study.STAGES)
        stamps.append([fingerprint(row) for row in (heard, projected, decoded)])
        decisions = decoded["result"]
        if any(decisions[r]["index"] != choices[r][i] for r in ROLES):
            raise ValueError("Row audit differs from sealed predictions")
        data.append((decisions, [{"words": c.get("words", [])} for c in heard["result"]], projected["result"]))
    if fingerprint(stamps) != lock["audit"]:
        raise ValueError("Row audit digest mismatch")
    return results["parts"]["focus"], source_rows, data


def owned_targets():
    output = {}
    for name, groups in GROUPS.items():
        with source(name) as table:
            for number in groups:
                values = table.read_row_group(number, columns=["answer_index"], use_threads=False)
                if values.num_rows != 100 or values.column_names != ["answer_index"]:
                    raise ValueError("Invalid reference projection")
                for i, target in enumerate(values.column(0).to_pylist(), 100 * number):
                    output[name, i] = target
    return output


def check_counts(observations, trials, published):
    def compare(values, sources, control):
        if (len(values) != control["n"] or len(set(shared.clusters(sources))) != control["groups"]
                or set(control["arms"]) != set(ROLES)):
            raise ValueError("Control cohort mismatch")
        for role in ROLES:
            actual = counts(values, role)
            if any(actual[k] != control["arms"][role][k] for k in ("correct", "accuracy")):
                raise ValueError("Published total mismatch")
            if role != "primary":
                diff = [int(q.correct["primary"]) - int(q.correct[role]) for q in values]
                paired = control["primary_minus"][role]
                if (paired["improved"], paired["lost"]) != (diff.count(1), diff.count(-1)):
                    raise ValueError("Published paired changes mismatch")

    compare(observations, trials, published["summary"])
    if set(published["tasks"]) != set(EXPECTED):
        raise ValueError("Expected all seven tasks")
    for task in EXPECTED:
        compare([q for q in observations if q.task == task], [q for q in trials if q.task == task],
                published["tasks"][task])


def run(commit):
    if DESIGN.read_bytes() != study.pretty(design()):
        raise SystemExit("Posthoc procedure changed")
    verify_release(commit)
    rows = prompts()
    control, trials, data = verified_trials(rows)
    refs = owned_targets()
    if set(refs) != {q.key for q in rows}:
        raise ValueError("Reference scope mismatch")
    observations = [observation(q, group, refs[q.key], *values)
                    for q, group, values in zip(rows, shared.clusters(trials), data, strict=True)]
    check_counts(observations, trials, control)
    details = recount(observations, shared.PLAN["ci"])
    output = WORK / "recount.json"
    immutable(output, study.pretty(details))
    summary = {
        "design": digest(DESIGN), "scores": digest(RESULTS), "lock": digest(shared.SEAL),
        "details": digest(output), "verified": {"rows": len(rows), "tasks": len(EXPECTED), "arms": len(ROLES)},
        "location": details["locations_needing_repair"],
        "subsets": {}, "no_answer": {},
    }
    for name, item in details["subsets"].items():
        if item["n"] >= 10:
            summary["subsets"][name] = {
                "n": item["n"], "clusters": item["clusters"], "chance": item["chance"],
                "correct": {role: arm["correct"] for role, arm in item["arms"].items()},
                "fallback": {role: arm["fallback"] for role, arm in item["arms"].items()},
                "effects": {k: v for k, v in item["paired"].items() if v["ci95"] is not None},
            }
    for name, gates in details["no_answer"].items():
        summary["no_answer"][name] = {
            key: {k: v for k, v in item.items() if k != "arms"} | {"reference": item["arms"][item["gate_role"]]}
            for key, item in gates.items()
        }
    immutable(REPORT, study.pretty(summary))
    print(REPORT, digest(REPORT), summary["verified"])


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--release-commit")
    args = parser.parse_args()
    if args.register:
        immutable(DESIGN, study.pretty(design()))
        print(DESIGN, digest(DESIGN))
    else:
        run(args.release_commit)


if __name__ == "__main__":
    main()
