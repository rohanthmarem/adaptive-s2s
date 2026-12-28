import itertools
import re
import subprocess
from pathlib import Path

from scripts.policy_ground_inputs import (
    PANEL,
    PLAN as BASE,
    clean_text,
    committed,
    dialogues,
    digest,
    parse,
    require,
    sha,
)

ROOT = Path("experiments/policy/retention")
STUDY = ROOT / "study.json"
VISIBLE = ROOT / "dialogues.json"
REFERENCES = ROOT / "references.json"
CALLS = ROOT / "calls.jsonl"
RESOURCES = ROOT / "resources.jsonl"
RECEIPT = ROOT / "predictions.json"
BALLOT = ROOT / "grades.json"
RESULT = ROOT / "result.json"
ARMS = ("natural", "replay", "move")
ORDERS = tuple(itertools.permutations(ARMS))
QUESTION = re.compile(r"(.+[.!]) ([^.!?]+\?)")


def condition(history, arm):
    require(arm in ARMS, "Unknown condition")
    turns = list(history)
    if arm == "natural" or len(turns) < 3 or "?" in turns[-1] or not turns[-2].endswith("?"):
        return turns
    match = QUESTION.fullmatch(turns[-3])
    if match:
        prefix, request = match.groups()
        if arm == "move":
            turns[-3] = prefix
        turns[-1] += " " + request
    return turns


def messages(history, arm):
    turns = condition(history, arm)
    return [{"role": "system", "content": BASE["systems"]["base"]}] + [
        {"role": "assistant" if i % 2 else "user", "content": text}
        for i, text in enumerate(turns)
    ]


def inputs():
    cases = parse(VISIBLE.read_bytes())
    development = {turn.casefold() for case in dialogues(PANEL).values() for turn in case}
    require(
        isinstance(cases, list)
        and len(cases) == len(set(map(digest, cases))) == 36
        and all(
            isinstance(case, list)
            and len(case) in (3, 5)
            and all(clean_text(v) and "\n" not in v and v.casefold() not in development for v in case)
            for case in cases
        ),
        "Expected distinct public dialogues disjoint from pilot turns",
    )
    return cases


def schedule(cases):
    order = sorted(range(len(cases)), key=lambda i: digest(["retention-v1", cases[i]]))
    return [(i, arm) for k, i in enumerate(order) for arm in ORDERS[k % len(ORDERS)]]


def requests():
    cases = inputs()
    return [messages(cases[i], arm) for i, arm in schedule(cases)]


def registration():
    raw = committed(STUDY)
    plan = parse(raw)
    bindings = plan["files"]
    for path, blob in bindings.items():
        if path == str(REFERENCES):
            actual = subprocess.check_output(
                ["git", "rev-parse", "--verify", f"HEAD:{path}"], stdin=subprocess.DEVNULL
            )
            require(actual.decode().strip() == blob, "Changed scoring reference")
        else:
            committed(Path(path), blob)
    prompts = requests()
    require(len(prompts) == len(set(map(digest, prompts))) == 108, "Missing or duplicate prompt")
    return {"study": sha(raw), "ordered_prompts": digest(prompts), "count": len(prompts)}
