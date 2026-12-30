from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from scripts import v6_reasoning_acts_text as text


PLAN = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/reasoning_acts_plan.json"
PLAN_SHA = "be1b4b16f575abebbd4c13b4bcdaf4b760410dd882c8b0605b559ebf269e0166"
WORKER_SHA = "36d0204c3444d086eac05d645cf040bad75bd90a4b15338268f43fa0f476a331"
FACT = re.compile(
    r'"([A-Za-z]+(?: [A-Za-z]+)*)" (has|lacks) approval and (has been reviewed|still awaits review)\.'
)


def protocol():
    if PLAN.is_symlink() or text.sha(PLAN) != PLAN_SHA or text.sha(text.__file__) != WORKER_SHA:
        raise ValueError("P54 plan or public worker changed")
    return json.loads(PLAN.read_bytes())


def parse(messages):
    if len(messages) != 4 or tuple(role for role, _ in messages) != text.ROLES:
        raise ValueError("Expected four ordered messages")
    system, history, confirmation, line = (s for _, s in messages)
    if system != text.SYSTEM or confirmation != "Understood." or not history.startswith(text.REQUEST + " "):
        raise ValueError("Unknown preference")
    rule, quote, rest = history[len(text.REQUEST) + 1:].partition('"')
    if not quote or rule not in (text.DIRECT + " ", text.NEGATED + " ", text.DIRECT + " " + text.OVERRIDE + " "):
        raise ValueError("Missing or ambiguous instructions")
    facts = {}
    tail = quote + rest
    for i in range(2):
        match = FACT.match(tail)
        if not match or match[1] in facts:
            raise ValueError("Malformed or repeated phrasebook entry")
        facts[match[1]] = match[2] == "has" and match[3] == "has been reviewed"
        tail = tail[match.end():]
        if i == 0:
            if not tail.startswith(" "):
                raise ValueError("Missing fact delimiter")
            tail = tail[1:]
    if tail or line not in facts or sum(facts.values()) != 1:
        raise ValueError("Unknown line or non-complementary facts")
    if text.OVERRIDE in rule:
        return ("Okay",) * 3
    decision = facts[line] != (rule.strip() == text.NEGATED)
    return "Okay", "Yes" if decision else "No", "Check"


@dataclass(frozen=True)
class Panel:
    rows: np.ndarray
    targets: np.ndarray
    parsed: np.ndarray


def panel():
    language = protocol()["language"]
    lines = language["glosses"]
    options = language["outputs"]
    if tuple(options) != text.WORDS or len(set(lines)) != 10:
        raise ValueError("Unexpected vocabulary")
    prompts = text.public_prompts()
    by_digest = {text.identity(row): i for i, row in enumerate(prompts)}
    indices = np.empty((10, 24), np.int64)
    truth = np.empty((10, 24, 3), np.int64)
    parsed = np.empty_like(truth)
    for p, line in enumerate(lines):
        order = (p & ~1, p | 1)
        for j, (missing, ready, reverse, mode) in enumerate(product(
            ("approval", "review"), range(2), range(2), language["modes"]
        )):
            request = [language["preference"], language["negated" if mode == "negated" else "direct"]]
            if mode == "override":
                request.append(language["override"])
            for position in ((1, 0) if reverse else (0, 1)):
                key = "ready" if position == ready else missing
                request.append(language["facts"][key].format(lines[order[position]]))
            row = (
                ("system", language["system"]), ("user", " ".join(request)),
                ("assistant", language["assistant"]), ("user", line),
            )
            index = by_digest.get(text.identity(row))
            if index is None or prompts[index] != row or not re.fullmatch("[A-Za-z]+(?: [A-Za-z]+)*", line):
                raise ValueError("Public prompt does not match the plan")
            indices[p, j] = index
            question = int((p % 2 == ready) == (mode == "negated"))
            truth[p, j] = (2, 2, 2) if mode == "override" else (2, question, 3)
            parsed[p, j] = [options.index(word) for word in parse(row)]
    if not np.array_equal(np.sort(indices.ravel()), np.arange(len(prompts))) or not np.array_equal(truth, parsed):
        raise ValueError("Unbalanced grid or contradictory target")
    for p in range(0, 10, 2):
        for a, b in zip(indices[p], indices[p + 1], strict=True):
            if prompts[a][:-1] != prompts[b][:-1] or prompts[a][-1] == prompts[b][-1]:
                raise ValueError("Mismatched counterfactual histories")
    return Panel(indices, truth, parsed)


def check_export(bank, tokenizer_dir):
    text.validate(bank)
    panel()
    sequences, choices = text.encode_prompts(*text.tokenizer_files(Path(tokenizer_dir)))
    if not np.array_equal(choices, bank["choices"]) or not np.array_equal(text.token_hashes(sequences), bank["tokens"]):
        raise ValueError("Local Qwen tokenizer disagrees with export")
    return sum(map(len, sequences))
