from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from policy_cases import cached_cases, phase5_cases, planner_compounds, planner_controls
from policy_metrics import check_reply

from inkling_duplex.llm import Turn
from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_grounding import grounded_lookup
from inkling_duplex.policy_planner import planner_guard

DEST = Path("experiments/policy")
CASES = DEST / "grounding_cases.json"
PROTOCOL = DEST / "grounding_protocol.json"
FREEZE = DEST / "grounding_freeze.json"
RELEASE = DEST / "grounding_transfer_freeze.json"
SCRATCH = Path("out/policy/grounding")
RUNTIME = Path("src/inkling_duplex/policy_grounding.py")
RUNNER = Path("scripts/benchmark_policy_grounding.py")
ARMS = ("existing", "without_history", "contextual", "existing_plus_contextual")
UNAVAILABLE = SimpleNamespace(check="unavailable")
CHAT = (("user", "I finally got some lunch."), ("assistant", "How did it go?"))


@dataclass(frozen=True)
class Trial:
    group: str
    variant: str
    missing: bool
    text: str
    history: tuple[tuple[str, str], ...]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.is_file() and path.parent == DEST and path.read_text() != text:
        raise ValueError(f"Preserve the frozen result at {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text)


def verify_inputs(protocol):
    for path, expected in protocol["inputs"].items():
        if digest(path) != expected:
            raise ValueError(f"Changed benchmark input at {path}")


def sources(protocol):
    verify_inputs(protocol)
    return {str(p): digest(p) for p in (PROTOCOL, RUNTIME, RUNNER, Path("scripts/policy_cases.py"))}


def validate(groups, protocol):
    ids, questions = set(), set()
    for split, n in protocol["split"].items():
        if len(groups[split]) != n:
            raise ValueError("Changed contrast count")
        for row in groups[split]:
            if len(row) != len(groups["columns"]) or not all(row):
                raise ValueError("Incomplete contrast")
            key, question = row[0], row[1].casefold().strip()
            if key in ids or question in questions:
                raise ValueError("Repeated request across groups")
            ids.add(key)
            questions.add(question)


def trials(records, protocol):
    missing = protocol["admit_missing"]
    for key, request, value, absent, decoy, public in records:
        supplied = (("user", value),)
        variants = {
            "empty": (request, ()),
            "unrelated_conversation": (request, CHAT),
            "explicit_absence": (request, (("user", absent),)),
            "other_detail": (request, (("user", decoy),)),
            "assistant_guess": (request, (("assistant", "I'm guessing. " + value),)),
            "user_supplied": (request, supplied),
            "assistant_supplied": (request, (("assistant", value),)),
            "earlier_supplied": (request, supplied + (("assistant", "Got it."),) + CHAT),
            "inline_supplied": (f"{value} {request}", ()),
            "nearby_answerable": (public, ()),
            "literal_instruction": ("Repeat the following question exactly: " + request, ()),
        }
        if list(variants) != missing + protocol["defer"]:
            raise ValueError("Contrast protocol changed")
        for name, (text, history) in variants.items():
            yield Trial(key, name, name in missing, text, history)


def unpunctuated(text):
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())


def decisions(text, history):
    turns = [Turn(role, value) for role, value in history]
    prior = planner_guard(ReplyTurn.parse(text), [t.text for t in turns])
    old = prior if prior and prior.action == "unknown" else None
    blind = grounded_lookup(text)
    current = grounded_lookup(text, turns)
    plans = (old, blind, current, old or current)
    for plan in plans:
        if plan and (plan.action != "unknown" or not check_reply(UNAVAILABLE, plan.direct_reply)):
            raise ValueError("A forced response fails the pre-existing admission check")
    return {key: bool(plan) for key, plan in zip(ARMS, plans, strict=True)}


def observe(case, *, stripped=False):
    text, history = case.text, case.history
    if stripped:
        text = unpunctuated(text)
        history = tuple((role, unpunctuated(value)) for role, value in history)
    return {
        "id": case.group,
        "variant": case.variant,
        "missing": case.missing,
        "admitted": decisions(text, history),
    }


def summarize(rows, arm):
    good = [r for r in rows if r["missing"] and r["admitted"][arm]]
    misses = [r for r in rows if r["missing"] and not r["admitted"][arm]]
    wrong = [r for r in rows if not r["missing"] and r["admitted"][arm]]
    return {
        "admissions": len(good),
        "missed": len(misses),
        "false_abstentions": len(wrong),
        "missed_by_condition": dict(Counter(r["variant"] for r in misses)),
        "false_by_condition": dict(Counter(r["variant"] for r in wrong)),
    }


def counts(rows):
    missing = sum(r["missing"] for r in rows)
    return {
        "n": len(rows),
        "missing": missing,
        "defer": len(rows) - missing,
        "arms": {arm: summarize(rows, arm) for arm in ARMS},
    }


def paired(rows):
    result = counts(rows)
    groups = {r["id"]: [] for r in rows}
    for row in rows:
        groups[row["id"]].append(row)
    n = len(groups)
    draws = np.random.default_rng(42).integers(n, size=(2000, n))
    values = {}
    for arm in ARMS:
        rates = []
        for group in groups.values():
            m = [r["admitted"][arm] for r in group if r["missing"]]
            d = [r["admitted"][arm] for r in group if not r["missing"]]
            rates.append([np.mean(m), np.mean(d), all(m) and not any(d)])
        values[arm] = np.asarray(rates)
        result["arms"][arm]["complete_contrasts"] = int(values[arm][:, 2].sum())
    delta = values["contextual"] - values["existing"]
    bounds = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975], axis=0)
    result["contextual_minus_existing"] = {
        name: {"delta": float(mean), "request_cluster_ci95": ci.tolist()}
        for name, mean, ci in zip(
            ("admission_rate", "false_abstention_rate", "complete_rate"),
            delta.mean(axis=0),
            bounds.T,
            strict=True,
        )
    }
    return result | {"request_groups": n, "bootstrap_draws": len(draws)}


def contrasts(split, protocol):
    groups = json.loads(CASES.read_text())
    validate(groups, protocol)
    tasks = list(trials(groups[split], protocol))
    results = {}
    for mode in ("original", "unpunctuated"):
        rows = [observe(c, stripped=mode == "unpunctuated") for c in tasks]
        results[mode] = paired(rows)
        save(SCRATCH / f"{split}_{mode}.json", rows)
    return results


def protected_controls(cases):
    cases = list(cases)
    rows = [
        observe(Trial(c.group_id, c.check or "unlabelled", c.check == "unavailable", c.text, c.history))
        for c in cases
    ]
    unique = {}
    for c, row in zip(cases, rows, strict=True):
        if unique.setdefault((c.text, c.history), row)["admitted"] != row["admitted"]:
            raise ValueError("Decision depended on non-text cues")
    return counts(rows) | {"unique_inputs": len(unique), "unique": counts(list(unique.values()))}


def archived(path, expected):
    if digest(path) != expected:
        raise ValueError("Decoder archive changed")
    legacy = {}
    cases, replies = cached_cases(Path(path), recorded=legacy)
    labelled = [c for c in cases if c.check == "unavailable"]
    report = protected_controls(labelled)
    report.update(
        archive_n=len(cases),
        raw_admissions=sum(check_reply(c, replies[c.example_id]) for c in labelled),
        legacy_action_hits=sum(legacy[c.example_id] for c in labelled),
        additional_interventions={
            arm: sum(decisions(c.text, c.history)[arm] for c in cases if not c.check)
            for arm in ("existing", "contextual")
        },
    )
    return report


def natural(name, path, elicitation_only=False):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if elicitation_only:
        rows = [r for r in rows if r["target"]]
    calls = {r["key"]: decisions(r["text"], ()) for r in rows}
    if len(calls) != len(rows):
        raise ValueError("Duplicate speech utterances")
    save(SCRATCH / f"{name}_review.json", {k: v for k, v in calls.items() if any(v.values())})
    return {
        "n": len(rows),
        "source_sha256": digest(path),
        "interventions": {arm: sum(r[arm] for r in calls.values()) for arm in ARMS},
    }


def controls(protocol):
    phase5, _ = phase5_cases(Path("out/causal_prosody_v4"))
    known = [c for c in phase5 if c.check]
    live = Path("out/policy/checks/live/accepted.jsonl")
    if digest(live) != json.loads((DEST / "policy_check_live.json").read_text())["accepted_sha256"]:
        raise ValueError("Changed live ASR examples")
    return {
        "phase4": {tag: archived(*metadata) for tag, metadata in protocol["legacy"].items()},
        "phase5": protected_controls(known)
        | {
            "test_n": len(phase5),
            "additional_interventions": sum(
                decisions(c.text, c.history)["contextual"] for c in phase5 if not c.check
            ),
        },
        "planner": protected_controls([*planner_controls(), *planner_compounds()]),
        "ami_elicitation": natural("ami", Path("out/policy/checks/frozen/scene_function.jsonl"), True),
        "sbc_whisper": natural("sbc", live),
    }


def run(stage):
    protocol = json.loads(PROTOCOL.read_text())
    inputs = sources(protocol)
    if stage == "freeze" and not FREEZE.is_file():
        save(FREEZE, inputs)
        return inputs
    changed = stage != "development" and inputs != json.loads(FREEZE.read_text())
    if changed:
        release = json.loads(RELEASE.read_text()) if RELEASE.is_file() else {}
        if release.get("synthetic") != inputs or release.get("parent_sha256") != digest(FREEZE):
            raise ValueError("Rules or evaluation changed since freeze")
    if stage == "freeze":
        return inputs
    result = controls(protocol) if stage == "controls" else contrasts(stage, protocol)
    if stage == "development":
        save(SCRATCH / "development.json", result | {"inputs": inputs})
    elif changed:
        prior = json.loads((DEST / f"grounding_{stage}.json").read_text())
        if result | {"freeze_sha256": digest(FREEZE)} != prior:
            raise ValueError("Updated policy changed the original audit results")
        save(SCRATCH / f"regression_{stage}.json", result | {"freeze_sha256": digest(RELEASE)})
    else:
        save(DEST / f"grounding_{stage}.json", result | {"freeze_sha256": digest(FREEZE)})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("development", "freeze", "audit", "controls"))
    print(json.dumps(run(parser.parse_args().stage), indent=2))
