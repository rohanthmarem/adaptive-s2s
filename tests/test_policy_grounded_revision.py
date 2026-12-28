import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import policy_grounded as study
from scripts import policy_grounded_revision as revision
from scripts import policy_grounded_targets as targets
from scripts.policy_grounded_author import (
    DELIVERIES,
    ContractError,
    context_id,
    digest,
    encoded,
    lines,
    parse,
)


def synthetic():
    inputs = []
    for i in range(7):
        context = {
            "system_prompt": "Speak plainly.",
            "script_text": f"Option {i}?",
            "history": [{"role": "assistant", "text": "Which option would help?"}],
        }
        labels = list(DELIVERIES if i else DELIVERIES[:-1])
        inputs.append(dict(context, id=context_id(context), deliveries=labels))
    inputs.sort(key=lambda row: row["id"])
    original, draft = [], []
    for i, row in enumerate(inputs):
        tails = {label: f"Try route {j}." for j, label in enumerate(row["deliveries"])}
        original.append({"id": row["id"], "core": f"Could we check route {i}?", "tails": tails})
        draft.append({"id": row["id"], "core": f"How about option {i}?", "tails": dict(tails)})
    return inputs, original, draft


def signoff(inputs, input_sha, author_sha):
    return {
        "input_sha256": input_sha, "author_sha256": author_sha,
        "cells": [
            {
                "id": key, "delivery": label, "core": "Q0", "tail_grounded": True,
                "first_natural": True, "last_natural": True, "first_fit": "P", "last_fit": "T",
            }
            for key, label in targets.cell_order(inputs)
        ],
    }


class RewriteTests(unittest.TestCase):
    def test_registration_rejects_a_different_revision_or_predecessor_blob(self):
        manifest = {
            "study": "P22", "new_sources": list(revision.SOURCES),
            "review": {"fields": list(targets.FIELDS)}, "pins": {"prior": "pinned"},
        }
        path = str(revision.REGISTRATION)
        files = {path: encoded(manifest), **dict.fromkeys(revision.SOURCES, b"synthetic")}
        current = {path: revision.REGISTRATION_BLOB}
        with patch.object(study, "committed") as committed, patch.object(study, "pinned"):
            committed.side_effect = [(files, current), ({}, manifest["pins"])]
            rules, sha, code = revision.registration()
            self.assertEqual((rules, sha), (manifest, digest(encoded(manifest))))
            self.assertEqual(code, dict.fromkeys(revision.SOURCES, digest(b"synthetic")))
            committed.side_effect = [(files, {path: "changed"})]
            with self.assertRaises(ContractError):
                revision.registration()
            committed.side_effect = [(files, current), ({}, {"prior": "changed"})]
            with self.assertRaises(ContractError):
                revision.registration()

    def test_each_context_requires_a_fresh_core_but_stock_phrases_can_overlap(self):
        inputs, old, new = synthetic()
        revision.check_rewrite(inputs, old, new)
        for changed in (old, new[:-1], new[::-1], [new[1], *new[1:]]):
            with self.assertRaises(ContractError):
                revision.check_rewrite(inputs, old, changed)
        new[-1]["core"] = old[-1]["core"].upper().replace("?", "!")
        with self.assertRaisesRegex(ContractError, "previous context core"):
            revision.check_rewrite(inputs, old, new)

    def test_reversal_relabeling_and_punctuation_do_not_hide_a_reused_reply(self):
        inputs, old, new = synthetic()
        new[1]["core"] = old[0]["tails"]["neutral"].lower()
        new[1]["tails"]["neutral"] = old[0]["core"].upper()
        with self.assertRaisesRegex(ContractError, "previous reply"):
            revision.check_rewrite(inputs, old, new)

    def test_missing_or_duplicate_tails_fail(self):
        inputs, old, new = synthetic()
        new[0]["tails"]["happy"] = new[0]["tails"]["neutral"]
        with self.assertRaises(ContractError):
            revision.check_rewrite(inputs, old, new)
        del new[0]["tails"]["happy"]
        with self.assertRaises(ContractError):
            revision.check_rewrite(inputs, old, new)

    def test_requires_registered_failure_even_if_replay_matches(self):
        expected = {"accepted": False, "cells": 34, "first_natural": 6, "last_natural": 6}
        correct = {"accepted": False, "cells": 34, "failures": {"first_natural": 6, "last_natural": 6}}
        revision.check_failure(correct, correct, expected)
        for update in (
            {"accepted": True}, {"accepted": 0}, {"cells": 33},
            {"failures": {"first_natural": 6, "last_natural": 5}},
        ):
            altered = correct | update
            with self.assertRaises(ContractError):
                revision.check_failure(altered, altered, expected)
        with self.assertRaises(ContractError):
            revision.check_failure(correct, correct | {"author": "different"}, expected)


class RevisionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.private = root / "private"
        self.private.mkdir()
        self.ledger = root / "ledger"
        self.enterContext(patch.object(study, "STUDY", self.ledger))
        for module in (revision, targets, study):
            self.enterContext(patch.object(module, "ROOT", self.private))
        self.enterContext(patch.object(study, "locked", side_effect=self.locked))
        self.enterContext(patch.object(targets, "code_hashes", return_value={"teacher": "frozen"}))
        self.inputs, original, self.draft = synthetic()
        self.input_sha = self.put("author_input.jsonl", lines(self.inputs))
        self.selection = study.receipt("selection", {"packets": {"author_input.jsonl": self.input_sha}})
        audit_sha = self.put("audit.jsonl", lines([{"synthetic": True}]))
        self.audit = study.receipt("audit", {"selection": self.selection, "audit_sha256": audit_sha, "totals": {}})
        first_sha = self.put("author.jsonl", lines(original))
        author = targets.author_record(first_sha)[0]
        self.original_author = study.receipt("author", author)
        failed = signoff(self.inputs, self.input_sha, first_sha)
        for i, cell in enumerate(failed["cells"]):
            cell["first_natural"] = i >= 6
            cell["last_natural"] = not 6 <= i < 12
        self.old_review_sha = self.put("approval.json", encoded(failed))
        failure = targets.approval_record(self.old_review_sha)[0]
        self.old_approval = study.receipt("approval", failure)
        self.rules = {
            "author_input": self.input_sha, "selection": self.selection,
            "failed_approval": {"accepted": False, "cells": 34, "first_natural": 6, "last_natural": 6},
            "private": {"author": "revised_author.jsonl", "approval": "revised_approval.json"},
            "author": {"contexts": 7, "cells": 34},
            "targets_binding": [
                "selection", "audit", "p20_author", "p20_approval", "revision",
                "revision_author", "revision_approval", "code",
            ],
        }
        self.registration = study.receipt("revision", self.rules)
        self.code = dict.fromkeys(revision.SOURCES, "frozen")
        self.enterContext(patch.object(revision, "registration", return_value=(self.rules, self.registration, self.code)))
        self.enterContext(patch.object(study, "verify_selection", return_value=(self.selection, {}, {"train": {}})))
        self.enterContext(patch.object(study, "audit_counts", return_value={}))
        self.matrices = self.enterContext(patch.object(
            targets, "matrices", return_value=(b"matrix", {"sha256": digest(b"matrix")}),
        ))
        self.draft_sha = self.put("revised_author.jsonl", lines(self.draft))
        self.ballot = signoff(self.inputs, self.input_sha, self.draft_sha)

    def put(self, name, raw):
        (self.private / name).write_bytes(raw)
        return digest(raw)

    def locked(self, name):
        raw = (self.ledger / f"{name}.json").read_bytes()
        return parse(raw), digest(raw)

    def approve(self):
        sha = self.put("revised_approval.json", encoded(self.ballot))
        return revision.seal("approval", sha)

    def test_complete_replay_includes_both_decisions_and_new_code(self):
        authored = revision.seal("author", self.draft_sha)
        self.assertEqual(authored, revision.seal("author", self.draft_sha))
        accepted = self.approve()
        self.assertTrue(accepted["accepted"])
        claim = revision.package(False)
        self.assertEqual(claim, revision.package(True))
        self.assertEqual(claim, revision.package(False))
        published, sha = self.locked("targets")
        self.assertEqual(sha, claim["targets"])
        self.assertEqual(published["binding"], {
            "selection": self.selection, "audit": self.audit,
            "p20_author": self.original_author, "p20_approval": self.old_approval,
            "revision": self.registration, "revision_author": authored["revision_author"],
            "revision_approval": accepted["revision_approval"], "code": self.code,
        })
        self.assertEqual(self.locked("approval")[1], self.old_approval)
        self.assertFalse(self.locked("approval")[0]["accepted"])

    def test_author_or_approval_cannot_be_reused_or_replaced(self):
        with self.assertRaises(ContractError):
            revision.seal("author", self.input_sha)
        revision.seal("author", self.draft_sha)
        with self.assertRaisesRegex(ContractError, "reuse the original signoff"):
            revision.seal("approval", self.old_review_sha)
        self.ballot["author_sha256"] = "old"
        with self.assertRaises(ContractError):
            self.approve()
        new = deepcopy(self.draft)
        new[0]["core"] = "Can we take the direct route?"
        replacement = self.put("revised_author.jsonl", lines(new))
        with self.assertRaisesRegex(ContractError, "Refusing to overwrite"):
            revision.seal("author", replacement)
        self.assertEqual(self.locked("revision_author")[0]["author_sha256"], self.draft_sha)

    def test_failed_second_order_cannot_train_or_be_overwritten(self):
        revision.seal("author", self.draft_sha)
        self.ballot["cells"][-1]["last_natural"] = False
        failure = self.approve()
        self.assertFalse(failure["accepted"])
        self.assertEqual(failure["failures"]["last_natural"], 1)
        with self.assertRaises(ContractError):
            revision.package(False)
        self.matrices.assert_not_called()
        self.ballot["cells"][-1]["last_natural"] = True
        with self.assertRaisesRegex(ContractError, "Refusing to overwrite"):
            self.approve()
        self.assertEqual(self.locked("revision_approval")[1], failure["revision_approval"])
        self.assertFalse((self.private / "targets.npz").exists())

    def test_changed_original_signoff_or_changed_code_blocks_publication(self):
        revision.seal("author", self.draft_sha)
        self.approve()
        self.code[revision.SOURCES[0]] = "changed"
        with self.assertRaises(ContractError):
            revision.package(False)
        self.code[revision.SOURCES[0]] = "frozen"
        self.put("approval.json", b"{}")
        with self.assertRaises(ContractError):
            revision.package(False)
        self.matrices.assert_not_called()

    def test_neither_archive_nor_receipt_can_be_overwritten(self):
        revision.seal("author", self.draft_sha)
        self.approve()
        self.put("targets.npz", b"older")
        with self.assertRaises(ContractError):
            revision.package(False)
        self.assertEqual((self.private / "targets.npz").read_bytes(), b"older")
        self.assertFalse((self.ledger / "targets.json").exists())
        (self.private / "targets.npz").unlink()
        saved = study.receipt("targets", {"different": True})
        with self.assertRaises(ContractError):
            revision.package(False)
        self.assertEqual(self.locked("targets")[1], saved)
        self.assertFalse((self.private / "targets.npz").exists())


if __name__ == "__main__":
    unittest.main()
