import argparse
import io
import json
from collections import Counter
from pathlib import Path

from scripts import policy_grounded as study
from scripts.policy_grounded_author import (
    LIMIT,
    ORDERS,
    PAD,
    ROOT,
    check_inputs,
    compile_rows,
    context_id,
    digest,
    parse,
    records,
    require,
    sentence,
)

from scripts.policy_grounded_tokens import open_tokenizer

SOURCES = (Path("scripts/policy_grounded_targets.py"), Path("tests/test_policy_grounded_targets.py"), Path("scripts/policy_grounded_tokens.py"), Path("tests/test_policy_grounded_tokens.py"))
TRAIN_LANGUAGE = Path("out/encoder_v6/replies/inputs/train_language.npz")
FIELDS = ("id", "delivery", "core", "tail_grounded", "first_natural", "last_natural", "first_fit", "last_fit")


def code_hashes():
    files, _ = study.committed(SOURCES)
    return {name: digest(raw) for name, raw in files.items()}


def submitted(name, sha):
    raw = (ROOT / name).read_bytes()
    require(digest(raw) == sha, f"Unreleased {name}")
    return raw


def cell_order(inputs):
    return [(row["id"], label) for row in inputs for label in row["deliveries"]]


def author_record(expected):
    selection, sha = study.locked("selection")
    inputs_sha = selection["packets"]["author_input.jsonl"]
    inputs = records(submitted("author_input.jsonl", inputs_sha))
    rows = records(submitted("author.jsonl", expected))
    require(check_inputs(inputs) == [row["id"] for row in rows], "Incomplete author assignment")
    for task, row in zip(inputs, rows, strict=True):
        require(
            set(row) == {"id", "core", "tails"} and isinstance(row["tails"], dict)
            and set(row["tails"]) == set(task["deliveries"])
            and all(sentence(text) for text in (row["core"], *row["tails"].values())),
            "Unrecognized author submission",
        )
    result = {
        "selection": sha, "input_sha256": inputs_sha, "author_sha256": expected,
        "cells": len(cell_order(inputs)), "code": code_hashes(),
    }
    return result, inputs, rows


def reviewed(inputs, approval, expected):
    require(
        set(approval) == {"input_sha256", "author_sha256", "cells"}
        and all(approval[k] == expected[k] for k in ("input_sha256", "author_sha256")),
        "Approval bound to different material",
    )
    cells = approval["cells"]
    require(
        isinstance(cells, list) and all(isinstance(c, dict) and set(c) == set(FIELDS) for c in cells)
        and [(c["id"], c["delivery"]) for c in cells] == cell_order(inputs),
        "Approval did not cover every delivery in order",
    )
    failures = Counter()
    for cell in cells:
        core = cell["core"]
        require(
            isinstance(core, str) and len(core) == 2 and core[0] in "UQGEIN?" and core[1] in "0CFB?"
            and all(type(cell[k]) is bool for k in FIELDS[3:6])
            and all(cell[k] in tuple("TPOM?") for k in FIELDS[6:]),
            "Invalid approval codes",
        )
        failures["core"] += core not in ("U0", "Q0")
        for field in FIELDS[3:6]:
            failures[field] += not cell[field]
        for field in FIELDS[6:]:
            failures[field] += cell[field] not in ("T", "P")
    return {"cells": len(cells), "failures": dict(failures), "accepted": not any(failures.values())}


def approval_record(expected):
    author, sha = study.locked("author")
    replay, inputs, rows = author_record(author["author_sha256"])
    require(replay == author, "Author commitment drift")
    report = reviewed(inputs, parse(submitted("approval.json", expected)), author)
    return {"approval_sha256": expected, "author": sha, **report}, inputs, rows


def replay_locks():
    selection, packets, panels = study.verify_selection()
    audit, audit_sha = study.locked("audit")
    codes = records(submitted("audit.jsonl", audit["audit_sha256"]))
    require(
        audit["selection"] == selection
        and audit["totals"] == study.audit_counts(packets, codes, panels["train"]),
        "Original audit drift",
    )
    approval, approval_sha = study.locked("approval")
    replay, inputs, rows = approval_record(approval["approval_sha256"])
    require(approval == replay and approval["accepted"], "Approval changed or failed")
    sources = {"selection": selection, "audit": audit_sha, "approval": approval_sha, "author": approval["author"]}
    return panels["train"], inputs, rows, sources


def expected_targets(clips, tokenizer, stop):
    table = {}
    for clip in clips:
        text = clip["target_reply"]
        if text not in table:
            table[text] = tokenizer.encode(text, add_special_tokens=False).ids + [stop]
    return [table[clip["target_reply"]] for clip in clips]


def right_pad(rows):
    width = max(map(len, rows))
    require(all(seq and PAD not in seq for seq in rows), "Empty or padded original text")
    return [seq + [PAD] * (width - len(seq)) for seq in rows]


def aligned(panel, replies, tokenizer, stop, target, pairs):
    clips = panel["clips"]
    require([list(pair) for pair in panel["pairs"]] == pairs, "Mismatch in training pair order")
    require(
        right_pad(expected_targets(clips, tokenizer, stop)) == target,
        "Original teacher tokens did not reproduce",
    )
    keys = [(context_id(row), row["delivery"]) for row in clips]
    require(set(keys) == set(replies), "Replacement outside registered panel")
    arrays = {order: right_pad([replies[key][order] for key in keys]) for order in ORDERS}
    first, last = arrays.values()
    for x, y in zip(first, last, strict=True):
        require(
            len(x) == len(y) <= LIMIT and x != y and x.index(stop) == y.index(stop)
            and x.count(stop) == y.count(stop) == 1,
            "Misaligned sentence permutations",
        )
    for i, j in pairs:
        for rows in arrays.values():
            require(
                rows[i] != rows[j] and rows[i].index(stop) == rows[j].index(stop),
                "Ambiguous or length-confounded training pair",
            )
    return arrays


def matrices(panel, inputs, draft):
    import numpy as np

    _, manifest, _, _ = study.pinned()
    record = manifest["inputs"]["train"]["data"]["language"]
    require(record["file"] == TRAIN_LANGUAGE.name, "Changed training packet")
    raw = TRAIN_LANGUAGE.read_bytes()
    require(digest(raw) == record["sha"], "Unpinned training language")
    tokenizer = open_tokenizer()
    stop = tokenizer.token_to_id("<|im_end|>")
    require(manifest["stops"][0] == stop, "Changed stop token")
    replies = compile_rows(inputs, draft, tokenizer)
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        require(set(archive.files) == set(record["shape"]), "Unregistered language fields")
        target, pairs = archive["target"], archive["pairs"]
        require(
            list(target.shape) == record["shape"]["target"]
            and list(pairs.shape) == record["shape"]["pairs"]
            and target.dtype == np.int32 and pairs.dtype == np.int64,
            "Invalid teacher arrays",
        )
        result = aligned(panel, replies, tokenizer, stop, target.tolist(), pairs.tolist())
    arrays = {name: np.asarray(rows, dtype="<i4") for name, rows in result.items()}
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    packed = stream.getvalue()
    with np.load(io.BytesIO(packed), allow_pickle=False) as check:
        require(
            tuple(check.files) == ORDERS
            and all(check[name].dtype == np.int32 and np.array_equal(check[name], x) for name, x in arrays.items()),
            "Published targets did not round trip",
        )
    facts = {
        "sha256": digest(packed), "shape": {k: list(x.shape) for k, x in arrays.items()},
        "dtype": "int32", "pad": PAD, "stop": stop, "train_language_sha256": record["sha"],
        "teacher_rows_verified": len(target), "pair_indices_verified": len(pairs),
        "order": manifest["inputs"]["train"]["order"],
    }
    return packed, facts


def package(verify):
    panel, inputs, draft, sources = replay_locks()
    raw, facts = matrices(panel, inputs, draft)
    result = {"binding": sources, **facts}
    if verify:
        previous, sha = study.locked("targets")
        require(previous == result and submitted("targets.npz", facts["sha256"]) == raw, "Reproduction failed")
    else:
        study.write_once(ROOT / "targets.npz", raw)
        sha = study.receipt("targets", result)
    return {"targets": sha, **facts}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("author", "approval"):
        commands.add_parser(name).add_argument("--sha", required=True)
    commands.add_parser("package")
    commands.add_parser("verify")
    args = parser.parse_args()
    if args.command == "author":
        record, _, _ = author_record(args.sha)
        result = {"author": study.receipt("author", record), "cells": record["cells"]}
    elif args.command == "approval":
        record, _, _ = approval_record(args.sha)
        result = {"approval": study.receipt("approval", record), **record}
    else:
        result = package(args.command == "verify")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
