import argparse
import json

from scripts import policy_grounded as study
from scripts import policy_grounded_targets as targets
from scripts.policy_grounded_author import (
    ROOT,
    check_inputs,
    digest,
    encoded,
    parse,
    records,
    replies,
    require,
    sentence,
)
from scripts.policy_reply_score import words

REGISTRATION = study.STUDY / "revision.json"
REGISTRATION_BLOB = "d8a7dc7cb60b9aad4ddf654d331b3d0f11789676"
SOURCES = ("scripts/policy_grounded_revision.py", "tests/test_policy_grounded_revision.py")


def registration():
    files, blobs = study.committed([REGISTRATION, *SOURCES])
    require(blobs[str(REGISTRATION)] == REGISTRATION_BLOB, "Revision protocol drift")
    raw = files[str(REGISTRATION)]
    rules = parse(raw)
    require(
        rules["study"] == "P22" and tuple(rules["new_sources"]) == SOURCES
        and tuple(rules["review"]["fields"]) == targets.FIELDS,
        "Revision scope changed",
    )
    _, old = study.committed(rules["pins"])
    require(old == rules["pins"], "Changed predecessor receipts or sources")
    study.pinned()
    return rules, digest(raw), {path: digest(files[path]) for path in SOURCES}


def check_failure(approval, replay, expected):
    require(
        encoded(approval) == encoded(replay)
        and approval["accepted"] is expected["accepted"] is False
        and approval["cells"] == expected["cells"]
        and all(
            approval["failures"][key] == expected[key] > 0
            for key in ("first_natural", "last_natural")
        ),
        "The registered unsuccessful signoff did not reproduce",
    )


def predecessor():
    rules, revision_sha, code = registration()
    selection, selected = study.locked("selection")
    audit, audit_sha = study.locked("audit")
    author, author_sha = study.locked("author")
    approval, approval_sha = study.locked("approval")
    require(
        selected == rules["selection"] == author["selection"] == audit["selection"]
        and rules["author_input"] == selection["packets"]["author_input.jsonl"] == author["input_sha256"]
        and approval["author"] == author_sha,
        "Original decision chain changed",
    )
    replay, inputs, prior = targets.approval_record(approval["approval_sha256"])
    check_failure(approval, replay, rules["failed_approval"])
    binding = {
        "selection": selected, "audit": audit_sha, "p20_author": author_sha,
        "p20_approval": approval_sha, "revision": revision_sha, "code": code,
    }
    return rules, binding, inputs, prior


def normalized_replies(rows):
    return {
        words(text)
        for row in rows
        for tail in row["tails"].values()
        for text in replies(row["core"], tail).values()
    }


def check_rewrite(inputs, prior, rows):
    ids = check_inputs(inputs)
    require(
        ids == [row["id"] for row in prior] == [row.get("id") for row in rows],
        "Revisions must cover the exact original contexts in order",
    )
    for task, old, row in zip(inputs, prior, rows, strict=True):
        require(
            set(row) == {"id", "core", "tails"} and isinstance(row["tails"], dict)
            and set(row["tails"]) == set(task["deliveries"])
            and all(sentence(text) for text in (row["core"], *row["tails"].values())),
            "Incomplete revision or invalid sentence",
        )
        sentences = [row["core"], *row["tails"].values()]
        require(len({text.casefold() for text in sentences}) == len(sentences), "Repeated sentence")
        require(words(old["core"]) != words(row["core"]), "A previous context core was reused")
    require(normalized_replies(prior).isdisjoint(normalized_replies(rows)), "A previous reply was reused")


def author_record(expected):
    rules, binding, inputs, prior = predecessor()
    rows = records(targets.submitted(rules["private"]["author"], expected))
    check_rewrite(inputs, prior, rows)
    count = len(targets.cell_order(inputs))
    require(
        len(rows) == rules["author"]["contexts"] and count == rules["author"]["cells"],
        "Changed revision population",
    )
    report = {
        "binding": binding, "input_sha256": rules["author_input"],
        "author_sha256": expected, "cells": count,
    }
    return report, inputs, rows


def approval_record(expected):
    author, author_sha = study.locked("revision_author")
    replay, inputs, draft = author_record(author["author_sha256"])
    require(encoded(author) == encoded(replay), "Revision author lock changed")
    rules, _ = study.locked("revision")
    old, _ = study.locked("approval")
    require(expected != old["approval_sha256"], "Cannot reuse the original signoff")
    approval = parse(targets.submitted(rules["private"]["approval"], expected))
    result = targets.reviewed(inputs, approval, author)
    return {
        "approval_sha256": expected, "author": author_sha,
        "revision": author["binding"]["revision"], **result,
    }, inputs, draft


def replay_locks():
    approval, approval_sha = study.locked("revision_approval")
    require(approval["accepted"] is True, "Revision signoff failed, training is closed")
    replay, inputs, draft = approval_record(approval["approval_sha256"])
    require(encoded(approval) == encoded(replay), "Revision signoff changed")
    author, author_sha = study.locked("revision_author")
    selected, packets, panels = study.verify_selection()
    audit, audit_sha = study.locked("audit")
    grades = records(targets.submitted("audit.jsonl", audit["audit_sha256"]))
    binding = {
        **author["binding"], "revision_author": author_sha, "revision_approval": approval_sha,
    }
    rules, revision_sha = study.locked("revision")
    require(
        set(binding) == set(rules["targets_binding"])
        and selected == binding["selection"] and revision_sha == binding["revision"]
        and audit_sha == binding["audit"]
        and audit["totals"] == study.audit_counts(packets, grades, panels["train"]),
        "Revised target binding or audit disagrees",
    )
    return panels["train"], inputs, draft, binding


def publish(raw, facts, binding, verify):
    require(
        "binding" not in facts and facts["sha256"] == digest(raw),
        "Revised target bytes did not match the receipt",
    )
    result = {"binding": binding, **facts}
    if verify:
        previous, sha = study.locked("targets")
        require(
            encoded(previous) == encoded(result) and targets.submitted("targets.npz", facts["sha256"]) == raw,
            "Revised targets did not reproduce",
        )
    else:
        path = study.STUDY / "targets.json"
        require(not path.is_symlink(), "Symlinked targets receipt")
        if path.exists():
            require(encoded(parse(path.read_bytes())) == encoded(result), "Cannot replace a different package")
        study.write_once(ROOT / "targets.npz", raw)
        sha = study.receipt("targets", result)
    return {"targets": sha, **facts}


def package(verify):
    panel, inputs, draft, binding = replay_locks()
    raw, facts = targets.matrices(panel, inputs, draft)
    return publish(raw, facts, binding, verify)


def seal(stage, expected):
    require(stage in ("author", "approval"), "Unknown revision stage")
    if stage == "author":
        report, _, _ = author_record(expected)
        summary = {"cells": report["cells"]}
    else:
        report, _, _ = approval_record(expected)
        summary = {name: report[name] for name in ("cells", "failures", "accepted")}
    name = "revision_" + stage
    return {name: study.receipt(name, report), **summary}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for stage in ("author", "approval"):
        sub.add_parser(stage).add_argument("--sha", required=True)
    sub.add_parser("package")
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.command in ("author", "approval"):
        result = seal(args.command, args.sha)
    else:
        result = package(args.command == "verify")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
