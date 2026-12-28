import unittest
from copy import deepcopy
from types import SimpleNamespace

from scripts import policy_grounded_targets as targets
from scripts.policy_grounded_author import PAD, ContractError, context_id


def fixtures():
    context = {
        "system_prompt": "Answer clearly.",
        "history": [{"role": "assistant", "text": "Tell me more."}],
        "script_text": "Which date?",
    }
    ident = context_id(context)
    labels = ["neutral", "sad"]
    inputs = [dict(context, id=ident, deliveries=labels)]
    panel = {
        "clips": [dict(context, delivery=d, target_reply=r) for d, r in zip(labels, ("17", "21"), strict=True)],
        "pairs": [(0, 1)],
    }
    replies = {
        (ident, label): {"core_first": [25, j, 0], "core_last": [j, 25, 0]}
        for j, label in enumerate(labels, 1)
    }
    return inputs, panel, replies


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.inputs, _, _ = fixtures()
        self.pins = {"input_sha256": "a" * 64, "author_sha256": "b" * 64}
        self.signoff = {
            **self.pins,
            "cells": [
                {
                    "id": ident, "delivery": label, "core": "Q0", "tail_grounded": True,
                    "first_natural": True, "last_natural": True, "first_fit": "P", "last_fit": "T",
                }
                for ident, label in targets.cell_order(self.inputs)
            ],
        }

    def test_signoff_binds_both_packets_and_delivery_order(self):
        self.assertTrue(targets.reviewed(self.inputs, self.signoff, self.pins)["accepted"])
        for key in self.pins:
            with self.assertRaises(ContractError):
                targets.reviewed(self.inputs, self.signoff | {key: "c" * 64}, self.pins)
        self.signoff["cells"].reverse()
        with self.assertRaises(ContractError):
            targets.reviewed(self.inputs, self.signoff, self.pins)

    def test_either_order_can_fail_without_dropping_cells(self):
        for field, value in (
            ("core", "QF"), ("core", "G0"), ("core", "U?"), ("first_fit", "M"), ("last_fit", "?"),
            ("first_natural", False), ("last_natural", False), ("tail_grounded", False),
        ):
            ballot = deepcopy(self.signoff)
            ballot["cells"][0][field] = value
            report = targets.reviewed(self.inputs, ballot, self.pins)
            self.assertFalse(report["accepted"])
            self.assertEqual(report["cells"], 2)
            self.assertEqual(report["failures"][field], 1)

    def test_numbers_cannot_impersonate_booleans(self):
        self.signoff["cells"][0]["last_natural"] = 1
        with self.assertRaises(ContractError):
            targets.reviewed(self.inputs, self.signoff, self.pins)


class TeacherTests(unittest.TestCase):
    def setUp(self):
        _, self.panel, self.replies = fixtures()
        self.target = [[17, 0], [21, 0]]
        self.pairs = [[0, 1]]

    def encode(self, text, add_special_tokens):
        self.assertFalse(add_special_tokens)
        return SimpleNamespace(ids=[int(text)])

    def aligned(self):
        return targets.aligned(self.panel, self.replies, self, 0, self.target, self.pairs)

    def test_replacement_keeps_row_and_pair_correspondence(self):
        arrays = self.aligned()
        self.assertEqual(arrays["core_first"], [[25, 1, 0], [25, 2, 0]])
        self.assertEqual(arrays["core_last"], [[1, 25, 0], [2, 25, 0]])
        self.assertEqual(targets.right_pad([[1, 0], [2, 3, 0]]), [[1, 0, PAD], [2, 3, 0]])

    def test_reject_teacher_or_pair_permutation(self):
        self.target.reverse()
        with self.assertRaises(ContractError):
            self.aligned()
        self.target.reverse()
        self.pairs[0].reverse()
        with self.assertRaises(ContractError):
            self.aligned()

    def test_reject_unregistered_replacement_and_unequal_orders(self):
        second = list(self.replies)[1]
        self.replies[second]["core_last"].insert(0, 13)
        with self.assertRaises(ContractError):
            self.aligned()
        del self.replies[second]
        with self.assertRaises(ContractError):
            self.aligned()


if __name__ == "__main__":
    unittest.main()
