import argparse
import hashlib
import os
import re
from pathlib import Path

import numpy as np

from scripts import v6_grounded_data as data
from scripts import v6_reversal_inputs as chat
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once

PLAN = Path("experiments/encoder_v6/grounded_plan.json")
INPUTS = PLAN.with_name("grounded_inputs.json")
WORK = Path("out/encoder_v6/grounded")
BLIND = ("original", "no_rule", "swapped", "no_cue")
SALT = "grounded-train-polarity-v1/"


def delivery(messages):
    if len(messages) != 4 or messages[-1][0] != "user":
        raise ValueError("Expected two complete user turns")
    text = messages[-1][1]
    match = re.fullmatch(r"(?:\[Private delivery: (neutral|sad)\]\n)?([^\n\[\]]+)", text)
    if not match or match[2].strip() != match[2]:
        raise ValueError("Expected one current request with at most one measured cue")
    return (*data.CUES, None).index(match[1]), match[2]


def interventions(messages):
    observed, words = delivery(messages)
    replaced = words if observed == 2 else f"[Private delivery: {data.CUES[1 - observed]}]\n{words}"
    prefix, sep, _ = messages[1][1].partition(". ")
    if not prefix or not sep:
        raise ValueError("Missing history boundary")
    return {
        "original": messages,
        "no_rule": (messages[0], ("user", prefix + "."), *messages[2:]),
        "swapped": messages[:-1] + (("user", replaced),),
        "no_cue": messages[:-1] + (("user", words),),
    }


def encode_row(messages, encode):
    prompt = chat.render(messages)
    code, _ = delivery(messages)
    tokens = encode(prompt)
    row = {"ids": np.asarray(tokens.ids, dtype=np.int64), "cue": code}
    offsets = np.asarray(tokens.offsets, dtype=np.int64)
    if offsets.shape != (len(row["ids"]), 2) or not len(offsets):
        raise ValueError("Missing prompt boundaries")
    position = 0
    for name, index in (("prior", 1), ("current", 3)):
        begin = prompt.index("<|im_start|>user\n", position) + len("<|im_start|>user\n")
        end = begin + len(messages[index][1])
        if prompt[begin:end] != messages[index][1]:
            raise ValueError("Changed template")
        mask = (offsets[:, 0] < end) & (offsets[:, 1] > begin)
        sub = offsets[mask]
        if (
            not len(sub)
            or sub[0, 0] != begin
            or sub[-1, 1] != end
            or not np.array_equal(sub[:-1, 1], sub[1:, 0])
            or (sub[:, 0] >= sub[:, 1]).any()
        ):
            raise ValueError("Noncontiguous or ambiguous user span")
        row[name] = mask
        position = end
    return row


def pack(messages, encode, width):
    n = len(messages)
    result = {
        "ids": np.full((n, width), -1, np.int64),
        "prior": np.zeros((n, width), bool),
        "current": np.zeros((n, width), bool),
        "cue": np.empty(n, np.int64),
    }
    for i, message in enumerate(messages):
        item = encode_row(message, encode)
        nids = len(item["ids"])
        if nids > width or item["ids"].min() < 0:
            raise ValueError("Prompt outside registered length or vocabulary")
        for k in ("ids", "prior", "current"):
            result[k][i, :nids] = item[k]
        result["cue"][i] = item["cue"]
    return result


def labels(examples):
    ids = {x.key.block for x in examples}
    if ids != set(range(384)) or len(examples) != 4096:
        raise ValueError("Unrecognized training structure")
    flipped = set(sorted(ids, key=lambda b: hashlib.sha256(f"{SALT}{b}".encode()).digest())[:192])
    target = np.asarray([x.key.permission for x in examples], dtype=bool)
    change = np.asarray([x.key.block in flipped and x.key.mode != "override" for x in examples])
    shuffled = target ^ change
    if target.sum() != 2048 or shuffled.sum() != 2048:
        raise ValueError("Lost balance")
    return {"target": target, "shuffled": shuffled}


def signature():
    files, _, pins = chat.assets()
    cfg = committed(PLAN)
    if (
        cfg["backbone"] != committed(chat.PLAN)["backbone"]
        or cfg["extraction"]["max_tokens"] != 192
        or cfg["training"]["salt"] != SALT
    ):
        raise ValueError("Grounded protocol changed")
    pins.update(
        {
            str(p): sha(p)
            for p in (
                PLAN,
                Path(cfg["data"]),
                Path("scripts/v6_grounded_data.py"),
                Path("scripts/v6_grounded_inputs.py"),
            )
        }
    )
    return {"tokenizer": files, "sources": pins, "template": chat.TEXT, "probe": chat.TOKENS}


def tables(build):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    proof = signature()
    tok = chat.tokenizer()
    tmpl = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        (chat.assets()[1] / "chat_template.jinja").read_text()
    )

    def encode(text):
        tokens = tok.encode(text, add_special_tokens=False)
        if tok.decode(tokens.ids, skip_special_tokens=False) != text:
            raise ValueError("Prompt did not survive encoding")
        return tokens

    def checked(messages):
        for item in messages:
            if chat.render(item) != tmpl.render(
                messages=[{"role": k, "content": v} for k, v in item],
                add_generation_prompt=True,
                enable_thinking=False,
            ):
                raise ValueError("Inconsistent prompt rendering")
        return pack(messages, encode, 192)

    train = data.train()
    arrays = checked([row.messages for row in train]) | labels(train)
    dev = [interventions(row) for row in data.blind()]
    if len(dev) != 512 or len(train) != 4096:
        raise ValueError("Incorrect population")
    first = []
    for prefix in ("Go", "Would"):
        choice = encode(prefix).ids
        if (
            len(choice) != 1
            or encode(prefix + " " + ("ahead" if prefix == "Go" else "you")).ids[0] != choice[0]
        ):
            raise ValueError("Unstable initial action token")
        first.append(choice[0])
    if first[0] == first[1]:
        raise ValueError("Duplicate action token")
    proof["action_tokens"] = first
    proof["tables"] = {}
    for name in ("train", *BLIND):
        table = arrays if name == "train" else checked([item[name] for item in dev])
        proof["tables"][name] = {
            "sha": chat.asset(WORK / (name + ".npz"), table, build),
            "rows": len(table["ids"]),
            "longest": int((table["ids"] >= 0).sum(-1).max()),
            "tokens": int((table["ids"] >= 0).sum()),
        }
    return proof


def frozen():
    receipt = committed(INPUTS)
    if (
        any(receipt[k] != v for k, v in signature().items())
        or set(receipt["tables"]) != {"train", *BLIND}
        or any(
            (WORK / (k + ".npz")).is_symlink() or digest(WORK / (k + ".npz")) != v["sha"]
            for k, v in receipt["tables"].items()
        )
    ):
        raise ValueError("Grounded payload mismatch")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    proof = tables(args.build)
    if args.build:
        write_once(INPUTS, proof)
    elif proof != frozen():
        raise ValueError("Regenerated inputs differ")
    print(
        digest(INPUTS),
        proof["action_tokens"],
        {k: v["longest"] for k, v in proof["tables"].items()},
    )
