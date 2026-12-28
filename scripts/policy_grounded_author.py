import argparse
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path("out/policy/grounded")
LOCK = Path("experiments/encoder_v6/qwen_lock.json")
LOCK_BLOB = "b63f734e58da009e4f19cb13985b2a5e567e0f6d"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TOKENIZER = Path("out/encoder_v6/qwen/0.8B") / REVISION / "tokenizer.json"
DELIVERIES = ("neutral", "happy", "sad", "angry", "fearful")
ORDERS = ("core_first", "core_last")
PAD = 248044
AUDIO = (248070, 248076, 248071)
LIMIT = 40


class ContractError(ValueError):
    pass


def require(ok, error):
    if not ok:
        raise ContractError(error)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def stamp(obj):
    return digest(encoded(obj))


def unique(fields):
    row = dict(fields)
    require(len(fields) == len(row), "Duplicate JSON key")
    return row


def parse(data):
    return json.loads(data, object_pairs_hook=unique)


def records(raw):
    require(raw.endswith(b"\n") and b"\r" not in raw, "Expected LF terminated JSONL")
    rows = [parse(line) for line in raw[:-1].split(b"\n")]
    require(all(isinstance(row, dict) for row in rows), "Expected objects")
    return rows


def lines(rows):
    return b"".join(encoded(row) + b"\n" for row in rows)


def context_id(row):
    return stamp([row["system_prompt"], row["history"], row["script_text"]])


def check_inputs(rows):
    keys = {"id", "system_prompt", "history", "script_text", "deliveries"}
    ids = []
    for row in rows:
        require(set(row) == keys and row["id"] == context_id(row), "Incorrect input context")
        labels = row["deliveries"]
        require(
            isinstance(labels, list) and len(labels) >= 2 and labels[0] == "neutral"
            and labels == [label for label in DELIVERIES if label in labels],
            "Unexpected delivery set",
        )
        ids.append(row["id"])
    require(ids == sorted(set(ids)), "Repeated or misordered context")
    return ids


def open_tokenizer():
    raw = LOCK.read_bytes()
    oid = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    require(oid == LOCK_BLOB, "Changed tokenizer receipt")
    expected = parse(raw)["inputs"]["tokenizer"]["tokenizer.json"]
    require(file_digest(TOKENIZER) == expected, "Unexpected tokenizer")
    os.environ.update(TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tags = ("<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", "<|endoftext|>")
    require(tuple(map(tokenizer.token_to_id, tags)) == (*AUDIO, PAD), "Changed special tokens")
    return tokenizer


def sentence(text):
    return (
        isinstance(text, str) and text and " ".join(text.split()) == text and text.isprintable()
        and re.search(r"""[.!?]["'’”]?$""", text) and re.search("[A-Za-z]", text)
        and not re.search(r"<\||</?think>|__PHASE6_AUDIO_SLOT__", text, re.I)
    )


def replies(core, tail):
    return {"core_first": core + " " + tail, "core_last": tail + " " + core}


def compile_rows(inputs, draft, tokenizer, *, inspect=False):
    ids = check_inputs(inputs)
    by_id = {row["id"]: row for row in inputs}
    require(all(set(row) == {"id", "core", "tails"} for row in draft), "Wrong author fields")
    submitted = [row["id"] for row in draft]
    expected = [i for i in ids if i in submitted] if inspect else ids
    require(submitted and submitted == expected, "Missing, duplicate, unknown or misordered author context")
    stop = tokenizer.token_to_id("<|im_end|>")
    require(type(stop) is int and stop not in (*AUDIO, PAD), "Unexpected stop")
    blocked = {PAD, *AUDIO, stop, *tokenizer.get_added_tokens_decoder()}

    def tokens(text):
        values = tokenizer.encode(text, add_special_tokens=False).ids
        require(values and not blocked.intersection(values), "Empty or reserved reply tokens")
        require(tokenizer.decode(values, skip_special_tokens=False) == text, "Reply did not round trip")
        return values

    result = {}
    failures = []
    for row in draft:
        ident, core, tails = row["id"], row["core"], row["tails"]
        labels = by_id[ident]["deliveries"]
        require(isinstance(tails, dict) and set(tails) == set(labels), "Wrong delivery coverage")
        require(all(sentence(t) for t in [core, *tails.values()]), "Expected complete clean sentences")
        require(len({t.casefold() for t in [core, *tails.values()]}) == len(labels) + 1, "Repeated sentence")
        prefix = tokens(core)
        counts = {}
        for label in labels:
            tail = tails[label]
            choices = {}
            for order, text in replies(core, tail).items():
                seq = tokens(text)
                first = prefix if order == "core_first" else tokens(tail)
                require(seq[:len(first)] == first and len(seq) > len(first), "Unstable token prefix")
                choices[order] = seq + [stop]
            result[ident, label] = choices
            counts[label] = [len(choices[o]) for o in ORDERS]
        lengths = {n for pair in counts.values() for n in pair}
        if inspect:
            print(json.dumps({"context": ids.index(ident) + 1, "lengths": counts}))
        if len(lengths) != 1 or max(lengths) > LIMIT:
            failures.append(ids.index(ident) + 1)
    require(not failures, f"Match both orders and all deliveries within 40 tokens at {failures}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-sha", required=True)
    parser.add_argument("--draft", type=Path, default=ROOT / "author.jsonl")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    raw = (ROOT / "author_input.jsonl").read_bytes()
    require(digest(raw) == args.input_sha, "Changed author packet")
    inputs = records(raw)
    require(len(inputs) == 7, "Expected seven training contexts")
    draft = args.draft.read_bytes()
    rows = records(draft)
    results = compile_rows(inputs, rows, open_tokenizer(), inspect=args.inspect)
    print(json.dumps({"sha256": digest(draft), "rows": len(rows), "cells": len(results), "complete": len(rows) == len(inputs)}))


if __name__ == "__main__":
    main()
