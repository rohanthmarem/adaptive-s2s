import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_prosem as ps
from scripts import v6_prosem_qwen_data as qd

PLAN = ps.RESULTS / "action_plan.json"
SPEC = json.loads(PLAN.read_bytes())
DATA = Path(SPEC["dataset"])
ROOT = Path("out/encoder_v6/action")
PANELS = {"train": "training_pairs", "dev": "validation_pairs", "stress": "stress_pairs"}


def records(source):
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    ids = [r["id"] for r in rows]
    if not rows or len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("Expected unique example identities")
    return {r["id"]: r for r in rows}


def learning_order(rows, refs):
    if rows.keys() != refs.keys():
        raise ValueError("Missing or unexpected reference")
    groups = defaultdict(list)
    for key, ref in refs.items():
        groups[ref["pair"]].append(key)
    order = []
    for pair, keys in sorted(groups.items()):
        if (
            len(keys) != 2
            or len({refs[k]["reply"].strip() for k in keys}) != 2
            or len({refs[k]["family"] for k in keys}) != 1
            or rows[keys[0]]["messages"] == rows[keys[1]]["messages"]
        ):
            raise ValueError(f"Incomplete contrast {pair}")
        order.extend(sorted(keys))
    return order


def pad(rows, limit, marker):
    if not rows or any(not r or len(r) > limit or marker in r for r in rows):
        raise ValueError("Empty or overlength sequence or embedded padding")
    data = np.full((len(rows), max(map(len, rows))), marker, dtype=np.int64)
    for i, tokens in enumerate(rows):
        data[i, : len(tokens)] = tokens
    return data


def history(example):
    if set(example) != {"id", "messages"}:
        raise ValueError("Unexpected model inputs")
    messages = example["messages"]
    if not messages or len(messages) % 2 != 1:
        raise ValueError("Expected a complete user turn")
    for index, message in enumerate(messages):
        if (
            set(message) != {"role", "content"}
            or message["role"] != ("user", "assistant")[index % 2]
            or not message["content"].strip()
            or "<|" in message["content"]
        ):
            raise ValueError("Malformed conversation")
    return messages


def tokenizer():
    from transformers import AutoTokenizer

    config = SPEC["frozen"]
    pins = qd.vocabulary_pins()
    if qd.TOKENIZER.name != config["revision"]:
        raise ValueError("Mismatched tokenizer revision")
    codec = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    stops = codec.convert_tokens_to_ids(SPEC["decoding"]["stopping"])
    if (
        codec.pad_token_id != config["pad"]
        or len(set(stops)) != 2
        or codec.eos_token_id != stops[0]
        or config["pad"] != stops[1]
    ):
        raise ValueError("Unexpected token markers")
    return codec, stops, pins


def render(codec, messages):
    text = codec.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = codec.encode(text, add_special_tokens=False)
    if not ids or codec.decode(ids, skip_special_tokens=False) != text:
        raise ValueError("Noncanonical prompt")
    return ids


def arrays(codec, stops, rows, refs):
    order = sorted(rows) if refs is None else learning_order(rows, refs)
    data = {}
    forbidden = set(codec.all_special_ids)
    marker = codec.pad_token_id
    cfg = SPEC["training"]
    histories = [history(rows[i]) for i in order]
    prompts = [render(codec, m) for m in histories]
    if len(set(map(tuple, prompts))) != len(prompts):
        raise ValueError("Repeated full context")
    data["full"] = pad(prompts, cfg["max_prompt"], marker)
    if refs is None:
        data["last"] = pad([render(codec, m[-1:]) for m in histories], cfg["max_prompt"], marker)
    else:
        responses = []
        for i, prompt in zip(order, prompts, strict=True):
            reply = refs[i]["reply"]
            tokens = codec.encode(reply, add_special_tokens=False)
            if (
                not tokens
                or forbidden.intersection(tokens)
                or codec.decode(tokens) != reply
                or codec.encode(codec.decode(prompt) + reply, add_special_tokens=False)
                != prompt + tokens
            ):
                raise ValueError("Invalid positive answer or token boundary")
            responses.append(tokens + [stops[0]])
        if any(a == b for a, b in zip(responses[::2], responses[1::2], strict=True)):
            raise ValueError("Identical reply tokens")
        data["target"] = pad(responses, cfg["max_reply"], marker)
    return order, data


def pack(directory):
    ps.checked(PLAN, ps.committed(PLAN))
    codec, stops, pins = tokenizer()
    cases, dependencies = {}, {}
    seen = set()
    contexts = set()
    for split, count_key in PANELS.items():
        path = DATA / f"{split}.inputs.jsonl"
        dependencies[path.name] = ps.committed(path)
        rows = records(path)
        if len(rows) != 2 * SPEC[count_key] or seen.intersection(rows):
            raise ValueError("Unexpected denominator or reused case")
        seen.update(rows)
        refs = None
        if split != "stress":
            answers = DATA / f"{split}.references.jsonl"
            dependencies[answers.name] = ps.committed(answers)
            refs = records(answers)
        order, data = arrays(codec, stops, rows, refs)
        marker = codec.pad_token_id
        for row in data["full"]:
            key = tuple(row[row != marker])
            if key in contexts:
                raise ValueError("Repeated prompt across splits")
            contexts.add(key)
        dest = directory / f"{split}.npz"
        np.savez(dest, **data)
        cases[split] = {
            "ids": order,
            "sizes": {k: list(v.shape) for k, v in data.items()},
            "sha": ps.digest(dest),
        }
    return {
        "panels": cases,
        "tokenizer": pins,
        "stops": stops,
        "design": ps.committed(PLAN),
        "inputs": dependencies,
    }
