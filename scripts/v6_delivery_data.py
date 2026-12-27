from pathlib import Path

import numpy as np

from scripts import v6_delivery_source as src
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_data as reply
from scripts.v6_translate_data import right_pad

DESIGN = ps.RESULTS / "delivery_plan.json"
PLAN = ps.checked(DESIGN, ps.digest(DESIGN))
FROZEN = PLAN["frozen"]
TRAINING = PLAN["training"]
TABLE = PLAN["table"]
PARTS = ("train", "validation")
ROOT = src.ROOT
FILES = (
    "scripts/v6_delivery_source.py",
    "scripts/v6_delivery_data.py",
    "scripts/v6_reply_data.py",
    "scripts/v6_prosem_audio.py",
    "scripts/v6_translate_data.py",
    "scripts/v6_prosem_qwen_data.py",
    "src/inkling_duplex/qwen_audio_runtime.py",
    "src/inkling_duplex/qwen_audio_bridge.py",
    "src/inkling_duplex/delivery_tokens.py",
)


def pins(files):
    return {name: ps.committed(Path(name)) for name in files}


def receipt(key):
    return ps.RESULTS / f"delivery_{key}.json"


def seal(key, record):
    ps.write_json(receipt(key), dict(design=ps.committed(DESIGN), **record))


def read(key):
    path = receipt(key)
    payload = ps.checked(path, ps.committed(path))
    if payload["design"] != ps.committed(DESIGN):
        raise ValueError("Delivery design changed")
    return payload


def token_prompt(render, text, count):
    tokens = render(
        system_prompt=PLAN["system"], history=[], user_text=text, num_audio_tokens=count
    )
    start, pad, end = FROZEN["audio_start_pad_end"]
    expected = [start] + [pad] * count + [end] if count else []
    if (
        not tokens
        or FROZEN["pad"] in tokens
        or min(tokens) < 0
        or [x for x in tokens if x in (start, pad, end)] != expected
        or (count and tokens[tokens.index(start) : tokens.index(start) + len(expected)] != expected)
    ):
        raise ValueError("Invalid audio markers")
    return tokens


def target_tokens(encode, reply_text, stops):
    seq = list(encode(reply_text))
    forbidden = {FROZEN["pad"], *stops, *FROZEN["audio_start_pad_end"]}
    if not seq or forbidden.intersection(seq) or min(seq) < 0:
        raise ValueError("Empty or reserved teacher content")
    return seq + [stops[0]]


def language(pairs, part, render, encode, stops):
    if part not in PARTS:
        raise ValueError("Only training and validation language is exportable")
    prompts, targets, kinds, dropped = [], [], [], []
    largest = duplicates = 0
    names = TABLE["posterior_order"]
    for a, b in pairs:
        if (
            a["split"] != part
            or b["split"] != part
            or a["text"] != b["text"]
            or a["utterance_id"] != b["utterance_id"]
            or a["delivery"] == b["delivery"]
        ):
            raise ValueError("Expected matched text and distinct deliveries within this split")
        prompt = token_prompt(render, a["text"], TABLE["tokens"])
        responses = [target_tokens(encode, x["teacher_response"], stops) for x in (a, b)]
        tokens = 2 * len(prompt) + sum(map(len, responses))
        if (
            len(prompt) > TRAINING["max_prompt"]
            or max(map(len, responses)) > TRAINING["max_reply"]
            or tokens > TRAINING["max_training_pair_tokens"]
        ):
            if part == "validation":
                raise ValueError("Oversized development pair")
            dropped.append(a["utterance_id"])
            continue
        duplicates += responses[0] == responses[1]
        largest = max(tokens, largest)
        prompts.extend([prompt, prompt])
        targets.extend(responses)
        kinds.extend([names.index(x["delivery"]) for x in (a, b)])
    if not prompts:
        raise ValueError("No complete training pairs")
    data = {
        "audio": right_pad(prompts, TRAINING["max_prompt"]),
        "target": right_pad(targets, TRAINING["max_reply"]),
        "pairs": np.arange(len(prompts), dtype=np.int32).reshape(-1, 2),
        "small": np.eye(len(names), dtype=np.float32)[kinds],
    }
    return data, {
        "pairs": len(data["pairs"]),
        "duplicates": duplicates,
        "over_limit": dropped,
        "max_prompt": data["audio"].shape[1],
        "max_reply": data["target"].shape[1],
        "max_tokens": largest,
    }


def dependencies():
    return pins(FILES) | {str(src.DESIGN): ps.committed(src.DESIGN)}


def prepare():
    from inkling_duplex.delivery_tokens import DELIVERIES, SLOTS

    if (
        list(DELIVERIES) != TABLE["posterior_order"]
        or list(DELIVERIES) != src.DATA["deliveries"]
        or SLOTS != TABLE["tokens"]
        or FROZEN != reply.FROZEN
        or PLAN["decoding"]["stopping"] != reply.PLAN["decoding"]["stopping"]
    ):
        raise ValueError("Incompatible type order or model identity")
    groups = src.pairs(src.read_index(), src.DATA["totals"])
    render, encode, stops = reply.tokenizer()
    record = {
        "dependencies": dependencies(),
        "stops": stops,
        "tokenizer": reply.qd.vocabulary_pins(),
        "inputs": {},
    }
    for part, expected in zip(PARTS, ("expected_train_pairs", "expected_dev_pairs"), strict=True):
        if len(groups[part]) != TRAINING[expected]:
            raise ValueError("Incomplete language panel")
        arrays, info = language(groups[part], part, render, encode, stops)
        path = ROOT / "language" / (part + ".npz")
        record["inputs"][part] = {"sha256": audio.publish(path, arrays), **info}
        print(
            part,
            info["pairs"],
            info["duplicates"],
            info["max_prompt"],
            info["max_reply"],
            info["max_tokens"],
            len(info["over_limit"]),
            flush=True,
        )
    seal("language", record)


if __name__ == "__main__":
    prepare()
