from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from policy_grounding_live_cases import INITIAL, PROTOCOL, train_files

from inkling_duplex.engine import Settings, generate_reply
from inkling_duplex.llm import Turn

ROOT = Path("out/policy/grounding/engine")
ARCHIVE = ROOT / "train_cases.json"
ARCHIVE_SHA256 = "80f2c7f058c9c252c151897e4d87385a2cec0a42b57499384453f33117cbe361"
MODES = ("raw", "guarded", "policy", "planner", "planner-text", "check-text")
HINT = "prior_cue_only"
ANSWER = "I don't have that detail here."
UNVERIFIED = "I can't verify that detail here."


def pick(keys, n):
    return sorted(keys, key=lambda k: hashlib.sha256(k.encode()).digest())[:n]


def sample(data):
    targets = {}
    for panel in ("primary", "probe"):
        for slot in ("ref", "arriveby", "leaveat"):
            for direct in (True, False):
                eligible = {
                    r["key"]: r
                    for r in data[panel]
                    if r["slot"] == slot
                    and not r["seen"]
                    and r["absent"]["engine"] == direct
                    and not r["user"]["engine"]
                }
                for key in pick(eligible, 2 if panel == "primary" else 1):
                    targets[(panel, key)] = eligible[key]
    for r in data["primary"]:
        if r["user"]["engine"]:
            targets[("known_error", r["key"])] = r
    for panel in ("other", "transaction"):
        for key in pick(data[panel], 6):
            targets[(panel, key)] = data[panel][key]
    return targets


def inputs(targets):
    probes = json.loads(INITIAL.read_text())["design"]["probes"]
    source = json.loads(PROTOCOL.read_text())["source"]
    needed = {key.split("/")[0] for _, key in targets}
    selected = {}
    for group in train_files(source, False):
        for dialog in group:
            name = dialog["dialogue_id"]
            if name in needed:
                selected[name] = [
                    Turn(
                        {"USER": "user", "SYSTEM": "assistant"}[t["speaker"]],
                        t["utterance"],
                    )
                    for t in dialog["turns"]
                ]
    for (panel, key), expected in targets.items():
        name, index, *_ = key.split("/")
        i = int(index)
        turns = selected[name]
        question, support = turns[i : i + 2]
        if question.role != "user" or support.role != "assistant":
            raise ValueError(key)
        prior = turns[:i]
        supplied = Turn("user", support.text)
        if panel == "transaction":
            yield panel, key, "absent", prior, question, expected
        elif panel == "other":
            yield panel, key, "user", [*prior, supplied], question, expected
        else:
            if panel == "probe":
                question = Turn("user", probes[expected["slot"]])
            for name, tail in {
                "absent": [],
                "user": [supplied],
                "assistant": [support],
                "alternate_user": [supplied, Turn("assistant", "Okay.")],
                "alternate_assistant": [Turn("user", "Is there an update?"), support],
            }.items():
                yield panel, key, name, [*prior, *tail], question, expected[name]


class Decoder:
    def __init__(self):
        self.prompts = []

    def stream(self, prompt, stats):
        self.prompts.append(prompt)
        yield "Delegated."


def check(config, prior, question, expected):
    history = [replace(t, cue_suffix=f'"{t.text}" {HINT}') if t.role == "user" else t for t in prior]
    history.append(replace(question, cue_suffix=f'"{question.text}" urgency=high evidence=good'))
    before = [replace(t) for t in history]
    decoder = Decoder()
    spoken, decision = [], {}
    generate_reply(
        decoder,
        config,
        history,
        lambda phrase, at: spoken.append(phrase),
        decision=decision,
    )
    if history != before:
        raise ValueError("History mutation")
    if expected:
        if decoder.prompts or decision != {"source": "grounding", "action": "unknown"}:
            raise ValueError("Expected local abstention")
        if spoken != [UNVERIFIED if any(t.role == "assistant" for t in prior) else ANSWER]:
            raise ValueError("Unexpected direct answer")
        return "direct"
    if spoken != ["Delegated."] or decision != {"source": "model"} or len(decoder.prompts) != 1:
        raise ValueError("Expected normal decode")
    prompt = decoder.prompts[0]
    if question.text not in prompt or any(t.text not in prompt for t in prior):
        raise ValueError("Dropped committed turn")
    if HINT in prompt:
        if config.reply_policy != "raw":
            raise ValueError("Historic cue reached a protected prompt")
        return "delegated_with_raw_prior_cues"
    return "delegated"


def run(*, admissions=False):
    raw = ARCHIVE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Regenerate original cases via benchmark_policy_grounding_live.py transfer")
    data = json.loads(raw)
    if admissions:
        selected = {("primary", row["key"]): row for row in data["primary"]}
    else:
        selected = sample(data)
    modes = ("check-text",) if admissions else MODES
    configs = {mode: Settings(reply_policy=mode, use_grounding=True, use_reasoning=True) for mode in modes}
    counts = {mode: Counter() for mode in configs}
    cases = Counter()
    for panel, key, condition, prior, question, reference in inputs(selected):
        if admissions and not reference["engine"]:
            continue
        cases[condition if admissions else panel] += 1
        for mode, config in configs.items():
            try:
                kind = check(config, prior, question, reference["engine"])
            except ValueError as error:
                raise ValueError((panel, key, condition, mode)) from error
            counts[mode][kind] += 1
    files = [
        "src/inkling_duplex/engine.py",
        "src/inkling_duplex/policy_grounding_live.py",
        "src/inkling_duplex/llm.py",
    ]
    if admissions:
        files.append("src/inkling_duplex/policy_grounding_scope.py")
    return {
        "archive_sha256": ARCHIVE_SHA256,
        "files": {file: hashlib.sha256(Path(file).read_bytes()).hexdigest() for file in files},
        "selected": dict(Counter(panel for panel, _ in selected)),
        "conditions_per_mode": dict(cases),
        "decisions": counts,
        "checked": sum(sum(c.values()) for c in counts.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--admissions",
        action="store_true",
        help="Recheck every original direct primary decision with check-text",
    )
    print(json.dumps(run(admissions=parser.parse_args().admissions), indent=2, sort_keys=True))
