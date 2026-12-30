import argparse
import os
from pathlib import Path

import numpy as np

from scripts import v6_grounded_inputs as original
from scripts import v6_reversal_inputs as chat
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once

PLAN = original.PLAN.with_name("rule_transfer_plan.json")
INPUTS = PLAN.with_name("rule_transfer_inputs.json")
WORK = original.WORK.parent / "rule_transfer"
REMOTE = ("original", "no_rule")


def fallback(prompt):
    cue, body = original.delivery(prompt)
    if prompt[0] != ("system", original.data.SYSTEM):
        raise ValueError("Unknown fallback instruction")
    if cue != 2:
        return prompt
    return prompt[:-1] + (("user", "[Private delivery: neutral]\n" + body),)


def lookup(prompts):
    keys = {x: i for i, x in enumerate(prompts)}
    if not keys or len(keys) != len(prompts):
        raise ValueError("Duplicate or absent transfer prompt")
    mapping = {"fallback": [], "swapped": [], "no_cue": []}
    for raw in prompts:
        current = fallback(raw)
        variants = original.interventions(raw)
        absent = variants["no_cue"]
        wanted = {
            "fallback": current,
            "swapped": fallback(variants["swapped"]),
            "no_cue": fallback(absent),
        }
        if absent not in keys or any(row not in keys for row in wanted.values()):
            raise ValueError("Incomplete delivery triplet")
        for name, twin in wanted.items():
            mapping[name].append(keys[twin])
    arrays = {k: np.asarray(rows, np.int64) for k, rows in mapping.items()}
    normal = arrays["fallback"]
    if np.unique(normal).size * 3 != 2 * len(prompts) or not np.array_equal(normal[normal], normal):
        raise ValueError("Require one missing, one sad and one neutral request per triplet")
    return arrays


def panel(prompts):
    return {
        "original": prompts,
        "no_rule": tuple(original.interventions(fallback(q))["no_rule"] for q in prompts),
    }


def signature():
    proof = original.signature()
    pins = proof["sources"]
    plan = committed(PLAN)
    if plan["backbone"] != committed(original.PLAN)["backbone"] or plan["inference"][
        "qa_tokens"
    ] != [10533, 27083]:
        raise ValueError("Unknown Qwen lock")
    pins.update(
        {
            str(path): sha(path)
            for path in (
                PLAN,
                PLAN.with_name("rule_transfer_data_plan.json"),
                Path("scripts/v6_rule_transfer_data.py"),
                Path("scripts/v6_rule_transfer_inputs.py"),
            )
        }
    )
    return proof


def tables(build):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    from scripts import v6_rule_transfer_data as data

    proof = signature()
    tokenizer = chat.tokenizer()
    tmpl = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        (chat.assets()[1] / "chat_template.jinja").read_text()
    )

    def encode(text):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if tokenizer.decode(tokens.ids, skip_special_tokens=False) != text:
            raise ValueError("Changed transfer prompt")
        return tokens

    prompts = data.blind()
    if len(prompts) != 1152:
        raise ValueError("Missing transfer examples")
    mapping = lookup(prompts)
    proof["lookup"] = chat.asset(WORK / "lookup.npz", mapping, build)
    proof["tables"] = {}
    for k, rows in panel(prompts).items():
        for item in rows:
            if chat.render(item) != tmpl.render(
                messages=[{"role": r, "content": v} for r, v in item],
                add_generation_prompt=True,
                enable_thinking=False,
            ):
                raise ValueError("Noncanonical prompt template")
        table = original.pack(rows, encode, 192)
        proof["tables"][k] = {
            "sha": chat.asset(WORK / (k + ".npz"), table, build),
            "rows": len(rows),
            "longest": int((table["ids"] >= 0).sum(-1).max()),
            "tokens": int((table["ids"] >= 0).sum()),
        }
    return proof


def frozen():
    proof = committed(INPUTS)
    if any(proof[k] != v for k, v in signature().items()) or set(proof["tables"]) != set(REMOTE):
        raise ValueError("Unbound transfer tables")
    for k in (*REMOTE, "lookup"):
        path = WORK / (k + ".npz")
        want = proof["lookup"] if k == "lookup" else proof["tables"][k]["sha"]
        if path.is_symlink() or digest(path) != want:
            raise ValueError("Changed prompt table")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    result = tables(args.build)
    if args.build:
        write_once(INPUTS, result)
    elif result != frozen():
        raise ValueError("Changed transfer inputs")
    print(digest(INPUTS), result["tables"])
