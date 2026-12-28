import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts import policy_grounded_author as author


def supplement(tokenizer, table, factory):
    for key in sorted(table, key=int):
        spec = table[key]
        token = spec["content"]
        if tokenizer.token_to_id(token) is None:
            tokenizer.add_tokens([factory(**spec)])
        author.require(
            tokenizer.token_to_id(token) == int(key), "Unexpected tokenizer extension ID"
        )


def open_tokenizer():
    raw = author.LOCK.read_bytes()
    oid = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    author.require(oid == author.LOCK_BLOB, "Changed tokenizer receipt")
    expected = author.parse(raw)["inputs"]["tokenizer"]
    tokenizer_file = author.TOKENIZER
    config = tokenizer_file.with_name("tokenizer_config.json")
    for path in (tokenizer_file, config):
        author.require(
            author.file_digest(path) == expected[path.name], "Unexpected tokenizer asset"
        )
    os.environ.update(TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")
    from tokenizers import AddedToken, Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    supplement(tokenizer, author.parse(config.read_bytes())["added_tokens_decoder"], AddedToken)
    tags = ("<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", "<|endoftext|>", "<|im_end|>")
    author.require(
        tuple(map(tokenizer.token_to_id, tags)) == (*author.AUDIO, author.PAD, 248046),
        "Changed special tokens",
    )
    return tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-sha", required=True)
    parser.add_argument("--draft", type=Path, default=author.ROOT / "author.jsonl")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--vocab-only", action="store_true")
    args = parser.parse_args()
    tokenizer = open_tokenizer()
    if args.vocab_only:
        print("verified", len(tokenizer.get_added_tokens_decoder()))
        return
    raw = (author.ROOT / "author_input.jsonl").read_bytes()
    author.require(author.digest(raw) == args.input_sha, "Changed author packet")
    inputs = author.records(raw)
    author.require(len(inputs) == 7, "Expected seven training contexts")
    draft = args.draft.read_bytes()
    rows = author.records(draft)
    results = author.compile_rows(inputs, rows, tokenizer, inspect=args.inspect)
    print(
        json.dumps(
            {
                "sha256": author.digest(draft),
                "rows": len(rows),
                "cells": len(results),
                "complete": len(rows) == len(inputs),
            }
        )
    )


if __name__ == "__main__":
    main()
