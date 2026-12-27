from __future__ import annotations

from reasoning_direct_records import LIMIT_S
from reasoning_direct_resume import AUTHORIZATION, INTERRUPTED, first_receipt, inputs, projection
from reasoning_direct_store import committed, digest, file_hash, read, require

AUDIT_SHA256 = "3582d9bbf9c15aa8ca8b7977a1041f3d63cb024444a083e5640d2942fdac9ad5"
PREFIX = [INTERRUPTED, {"status": "timeout", "wall_s": LIMIT_S, "result": None}]


def verify_prefix(journal, audit, history):
    offset = len(PREFIX)
    require(audit["phase"] == "dev" and journal.context_id == audit["context"]
            and audit["deadline_s"] == LIMIT_S == 16
            and audit["next_unsent_index"] == offset
            and len(journal.rows) - offset == audit["unsent"] == 94,
            "Unexpected development context or request count")
    require(history[:offset] == PREFIX and len(history) <= len(journal.rows),
            "Missing first interruption or second timeout")
    require(digest(projection(journal, history[:offset])) == audit["prefix_sha256"]
            and digest(journal.rows[offset:]) == audit["suffix_sha256"],
            "Changed attempted prefix or ordered suffix")
    for index, pin in zip(range(offset), audit["prefix"], strict=True):
        marker, receipt = journal.paths(index)
        require(pin["index"] == index and pin["status"] == PREFIX[index]["status"]
                and pin["wall_s"] == PREFIX[index]["wall_s"]
                and file_hash(marker) == pin["marker_sha256"]
                and file_hash(receipt) == pin["receipt_sha256"], "Prior attempt changed")


def unsent(journal, audit):
    history = journal.replay()
    verify_prefix(journal, audit, history)
    require(len(history) == len(PREFIX), "A later attempt already exists")
    return range(len(history), len(journal.rows))


def verified_suffix(study):
    from reasoning_direct_headroom import verify_inputs
    from reasoning_direct_runtime import verify_pin

    report = study.public(AUTHORIZATION + "_audit")
    stop = study.public(AUTHORIZATION + "_stop")
    committed(report)
    committed(stop)
    require(file_hash(report) == AUDIT_SHA256, "Changed interruption audit")
    audit = read(report)
    require(file_hash(stop) == audit["receipt_sha256"]
            and file_hash(study.public(AUTHORIZATION)) == audit["authorization_sha256"],
            "Changed prior run receipt or authorization")
    journal, rules = inputs(study, verify_inputs(study))
    require(verify_pin(study, rules) == audit["runtime_sha256"], "Changed native runtime")
    first_receipt(journal, rules)
    return journal, unsent(journal, audit)
