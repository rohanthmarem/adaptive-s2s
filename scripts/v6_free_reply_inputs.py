import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts import v6_free_reply_data as data
from scripts import v6_grounded_inputs as grounded
from scripts import v6_reversal_inputs as chat
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


PLAN = Path("experiments/encoder_v6/free_reply_data_plan.json")
INPUTS = PLAN.with_name("free_reply_inputs.json")
ROOT = WORK = Path("out/encoder_v6/free_reply")
ROWS = {"train": 1024, "dev": 512}
HINTS = {
    "plain": "",
    "direct": " Private hint if a step was saved: offer it directly.",
    "permission": " Private hint if a step was saved: ask permission first.",
}
READER_WIDTH = 192
PROMPT_WIDTH = 256
TARGET_WIDTH = 48
EOS = 248046


def fallback(prompt):
    cue, body = grounded.delivery(prompt)
    if prompt[0] != ("system", data.SYSTEM):
        raise ValueError("Unknown free-reply fallback policy")
    if cue != 2:
        return prompt
    return prompt[:-1] + (("user", "[Private delivery: neutral]\n" + body),)


def _render(messages, template):
    text = chat.render(messages)
    if text != template.render(
        messages=[{"role": role, "content": content} for role, content in messages],
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        raise ValueError("Free-reply prompt differs from the pinned chat template")
    return text


def _encode(tokenizer, text):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if (
        not encoded.ids
        or any(type(x) is not int or not 0 <= x < 248320 for x in encoded.ids)
        or tokenizer.decode(encoded.ids, skip_special_tokens=False) != text
    ):
        raise ValueError("Invalid or lossy tokenization")
    return encoded


def pack(prompts, tokenizer, template):
    positions = {prompt: i for i, prompt in enumerate(prompts)}
    if not prompts or len(positions) != len(prompts):
        raise ValueError("Missing or repeated original prompts")
    reader = [fallback(prompt) for prompt in prompts]
    table = grounded.pack(reader, lambda text: _encode(tokenizer, text), READER_WIDTH)
    if not np.isin(table["cue"], (0, 1)).all():
        raise ValueError("Unresolved reader cue")
    for name, hint in HINTS.items():
        matrix = np.full((len(prompts), PROMPT_WIDTH), -1, np.int64)
        for i, prompt in enumerate(prompts):
            view = (("system", prompt[0][1] + hint), *prompt[1:])
            ids = _encode(tokenizer, _render(view, template)).ids
            if len(ids) > PROMPT_WIDTH:
                raise ValueError("Decoder prompt exceeds budget")
            matrix[i, :len(ids)] = ids
        table[name] = matrix
    for i, resolved in enumerate(reader):
        j = positions.get(resolved)
        if j is None:
            _render(resolved, template)
        elif not np.array_equal(table["ids"][i], table["plain"][j, :READER_WIDTH]):
            raise ValueError("Reader and generator disagree on the same effective cue")
    return table


def pack_targets(pairs, tokenizer):
    targets = np.full((len(pairs), 2, TARGET_WIDTH), -1, np.int64)
    for i, pair in enumerate(pairs):
        if not isinstance(pair, tuple) or len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("Expected two different training replies")
        for j, text in enumerate(pair):
            if not isinstance(text, str) or text != text.strip() or len(text.splitlines()) != 1:
                raise ValueError("Expected one nonempty reply")
            ids = _encode(tokenizer, text).ids
            if (
                len(ids) >= TARGET_WIDTH
                or max(ids) >= 248044
                or _encode(tokenizer, text + "<|im_end|>").ids != [*ids, EOS]
            ):
                raise ValueError("Invalid target length, special token or terminal boundary")
            targets[i, j, :len(ids)] = ids
            targets[i, j, len(ids)] = EOS
    return targets


def signature():
    proof = grounded.signature()
    plan = committed(PLAN)
    if (
        plan["study"] != "P46"
        or plan["seed"] != data.SEED
        or any(plan[split]["rows"] != n for split, n in ROWS.items())
        or plan["train"]["gold_hints"]
        or plan["train"]["targets_per_row"] != 2
        or plan["format"]["reader_token_budget_to_verify"] != READER_WIDTH
        or plan["format"]["generator_prompt_budget_to_verify"] != PROMPT_WIDTH
        or plan["format"]["missing_cue_default"] != "neutral"
        or plan["source"] != "scripts/v6_free_reply_data.py"
    ):
        raise ValueError("Unknown P46 input contract")
    proof["sources"].update({
        str(path): sha(path)
        for path in (PLAN, Path(plan["source"]), Path("scripts/v6_free_reply_inputs.py"))
    })
    return proof | {"study": "P46", "reader_missing": "neutral", "hints": HINTS}


def encoder():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    template = chat.assets()[1] / "chat_template.jinja"
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return chat.tokenizer(), environment.from_string(template.read_text(encoding="utf-8"))


def _layout(table):
    result = {}
    for name, array in table.items():
        entry = {"shape": list(array.shape), "dtype": str(array.dtype)}
        if name in ("ids", *HINTS, "targets"):
            lengths = (array >= 0).sum(-1)
            entry.update(tokens=int(lengths.sum()), longest=int(lengths.max()))
        result[name] = entry
    return result


def _check_layout(split, layout):
    n = ROWS[split]
    schema = {
        "ids": ([n, READER_WIDTH], "int64"),
        "prior": ([n, READER_WIDTH], "bool"),
        "current": ([n, READER_WIDTH], "bool"),
        "cue": ([n], "int64"),
        **{view: ([n, PROMPT_WIDTH], "int64") for view in HINTS},
    }
    if split == "train":
        schema["targets"] = ([n, 2, TARGET_WIDTH], "int64")
    if {name: (item["shape"], item["dtype"]) for name, item in layout.items()} != schema:
        raise ValueError("Unexpected free-reply table layout")


def tables(build):
    if WORK.is_symlink():
        raise ValueError("Redirected input directory")
    proof = signature()
    tokenizer, template = encoder()
    examples = data.train()
    prompts = {"train": tuple(e.messages for e in examples), "dev": data.blind()}
    if any(len(prompts[s]) != n for s, n in ROWS.items()) or not set(prompts["train"]).isdisjoint(prompts["dev"]):
        raise ValueError("Wrong partition sizes or overlapping examples")
    arrays = {split: pack(rows, tokenizer, template) for split, rows in prompts.items()}
    arrays["train"]["targets"] = pack_targets(tuple(e.targets for e in examples), tokenizer)
    proof["tables"] = {}
    for split, table in arrays.items():
        layout = _layout(table)
        _check_layout(split, layout)
        proof["tables"][split] = {
            "sha": chat.asset(WORK / f"{split}.npz", table, build),
            "rows": len(prompts[split]),
            "layout": layout,
        }
    return proof


def frozen():
    if INPUTS.is_symlink() or WORK.is_symlink():
        raise ValueError("Redirected free-reply inputs")
    proof = committed(INPUTS)
    if {k: v for k, v in proof.items() if k != "tables"} != signature() or set(proof["tables"]) != set(ROWS):
        raise ValueError("Unbound free-reply receipt")
    for split, rows in ROWS.items():
        path = WORK / f"{split}.npz"
        entry = proof["tables"][split]
        _check_layout(split, entry["layout"])
        if (
            entry["rows"] != rows or path.is_symlink()
            or not path.is_file() or digest(path) != entry["sha"]
        ):
            raise ValueError("Changed free-reply table")
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if INPUTS.is_symlink() or (args.verify and not INPUTS.is_file()):
        raise ValueError("Missing or redirected input receipt")
    proof = tables(args.prepare and not INPUTS.exists())
    if args.prepare:
        write_once(INPUTS, proof)
    if INPUTS.read_bytes() != (json.dumps(proof, indent=2, allow_nan=False) + "\n").encode():
        raise ValueError("Changed free-reply input replay")
    print(digest(INPUTS), proof["tables"])


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()
