from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from inkling_duplex.llm import Turn
from inkling_duplex.policy_grounding_live import engine_lookup
from inkling_duplex.policy_grounding_scope import scoped_lookup

CASES = Path("experiments/policy/grounding_scope_cases.json")
CHALLENGE = Path("experiments/policy/grounding_scope_paraphrases.json")
SCOPE = Path("src/inkling_duplex/policy_grounding_scope.py")


def contexts(panel, data):
    for text in data[panel]:
        if panel.endswith("_prior"):
            yield data["followup"], [Turn("user", text), Turn("assistant", "Okay.")]
        else:
            yield text, []


def evaluate(panel, data, configs):
    affirmative = "affirmative" in panel
    previous, current, lost, errors = 0, 0, [], []
    for i, (question, prior) in enumerate(contexts(panel, data)):
        before = engine_lookup(question, prior)
        after = scoped_lookup(question, prior)
        if after and after != before:
            raise ValueError("Scope changed or added a direct response")
        previous += bool(before)
        current += bool(after)
        if affirmative and before and not after:
            lost.append(i)
        if bool(after) != affirmative:
            errors.append(i)
        if configs:
            from inkling_duplex.engine import plan_turn

            for settings in configs:
                trace = {}
                history = [*prior, Turn("user", question)]
                _, direct = plan_turn(settings, history, decision=trace)
                if direct != (after.direct_reply if after else "") or trace.get("source") != (
                    "grounding" if after else "model"
                ):
                    raise ValueError((panel, i, settings.reply_policy, direct, trace))
    return {
        "n": len(data[panel]),
        "initial_direct": previous,
        "scoped_direct": current,
        "lost_direct": lost,
        "errors_zero_based": errors,
    }


def run(*, engine=False):
    initial = json.loads(CASES.read_text())
    challenge = json.loads(CHALLENGE.read_text())
    if hashlib.sha256(SCOPE.read_bytes()).hexdigest() != challenge["guard_sha256"]:
        raise ValueError("The release helper changed after the paraphrase challenge was written")
    configs = []
    if engine:
        from inkling_duplex.engine import Settings

        configs = [
            Settings(reply_policy=mode, use_grounding=True, use_reasoning=True)
            for mode in ("raw", "guarded", "policy", "planner", "planner-text", "check-text")
        ]
    return {
        "sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (SCOPE, CASES, CHALLENGE)
        },
        "panels": {
            panel: evaluate(panel, data, configs)
            for data in (initial, challenge)
            for panel, rows in data.items()
            if isinstance(rows, list)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", action="store_true", help="Verify the opt-in routing in all six modes")
    print(json.dumps(run(engine=parser.parse_args().engine), sort_keys=True, indent=2))
