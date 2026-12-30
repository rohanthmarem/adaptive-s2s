from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path
from string import ascii_lowercase
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import v6_grounding_transfer as panel
from scripts import v6_grounding_transfer_pack as data
from scripts import v6_grounding_transfer_run as run


def draft():
    topics = [
        [f"trim widget{x}", f"paint widget{x}", f"the shed{x}", f"the yard{x}"]
        for x in ascii_lowercase
    ]
    styles = []
    for i, x in enumerate(ascii_lowercase[:12]):
        words = "AX over BY" if i < 6 else "BY aside for AX"
        styles.append([
            f"Entry {x}. I [finalized|did not finalize] {words}.",
            f"Revision {x}. I [recorded|ruled out] {words}.",
            f"Code {x}. I [agree|cannot agree] on {words}.",
            f"Record {x}. I chose AX near ROOM.",
            f"Missing {x}. Nothing settled at ROOM.",
        ])
    return {"topics": topics, "styles": styles}


class WordingTests(unittest.TestCase):
    def test_incomplete_ambiguous_and_unbalanced_templates(self):
        for index, entry in (
            (0, "AX and BY."), (1, "AX [yes|yes] BY."), (1, "AX [no|possibly] BY BY."),
            (2, "AX [yes|no] [tiny|large] BY."), (2, "AX [yes|AX] BY."),
            (0, "AX [yes|that was not really possible after all] BY."),
            (3, "I chose BY near ROOM."), (4, "Nothing ROOM at 8."), (4, "AX in ROOM."),
        ):
            style = draft()["styles"][0]
            style[index] = entry
            with self.subTest(frame=index, text=entry), self.assertRaises(ValueError):
                data.carriers(style)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            data.parse(b'{"topics":[],"topics":[],"styles":[]}')
        raw = draft()
        raw["styles"][1] = raw["styles"][0]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            data.parse(panel.encoded(raw))

    def test_exclusions_are_ordered_and_not_cooccurrence_only(self):
        rows = draft()["topics"]
        self.assertEqual(data._overlap("trim widgeta", [("widgeta", "then", "trim")]), False)
        self.assertTrue(data._overlap("trim widgeta", [("trim", "this", "widgeta")]))
        rows[1][2] = rows[2][2]
        topics, forms, counts = data.choose(rows, ("Trim this widgeta.",))
        self.assertEqual(counts, {"training_overlap": 1, "repeated_noun_or_location": 1})
        self.assertEqual(topics[0], tuple(rows[1]))
        self.assertEqual(topics[1], tuple(rows[3]))
        self.assertEqual(topics[-1], tuple(rows[-1]))
        self.assertEqual(len(forms), 192)
        self.assertEqual(len({item for item, _ in forms.values()}), 48)
        self.assertEqual(forms["painting the widgetb"], ("paint widgetb", "DOING"))
        self.assertTrue(set(forms).isdisjoint(data.native._PHRASES))
        with self.assertRaises(ValueError):
            data.choose(rows[:24], ("Trim this widgeta.",))

    def test_identifier_hash_order_exclusion_and_low_supply(self):
        codes, size = data.identifiers(("Fields 123, 456, 123.",))
        values = {str(k) for k in range(100, 1000)} - {"123", "456"}
        ranked = sorted(values, key=lambda x: hashlib.sha256(("P82/identifier/" + x).encode("ascii")).digest())
        self.assertEqual(size, 898)
        self.assertEqual(sum(codes, ()), tuple(ranked[:48]))
        scarce, left = data.identifiers((" ".join(str(k) for k in range(100, 997)),))
        self.assertEqual(left, 3)
        self.assertEqual(set(sum(scarce, ())), {"997", "998", "999"})
        self.assertTrue(all(a != b for a, b in scarce))
        with self.assertRaises(ValueError):
            data.identifiers((" ".join(str(k) for k in range(100, 999)),))


class PacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inventory = ("Handle the earlier issue 123.",)
        cls.draft = draft()
        cls.pack = data.build(panel.encoded(cls.draft), cls.inventory)

    def test_packet_and_eligibility_counts(self):
        bank = self.pack
        self.assertEqual(len(bank.priors), 4608)
        self.assertEqual(len(set(bank.priors)), 4608)
        self.assertEqual(len({k.address for k in bank.keys}), 4608)
        self.assertEqual(panel.visible(bank.public()), bank.priors)
        self.assertEqual(bank.inventory["full_minimal_pairs"], 1728)
        self.assertEqual(bank.inventory["first_option_counts_by_family"], [288] * 3)
        self.assertEqual(bank.inventory["new_identifiers"], 48)
        self.assertFalse(bank.inventory["identifier_reuse"])
        self.assertTrue(all(set(json.loads(row)) == {"prior"} for row in bank.public().splitlines()))
        refs = [json.loads(row)["ref"] for row in bank.private().splitlines()]
        self.assertEqual(refs, sorted(hashlib.sha256(p.encode()).hexdigest() for p in bank.priors))

    def test_derive_both_actions_and_availability_from_written_marker(self):
        assignments = {}
        for prior, key in zip(self.pack.priors, self.pack.keys, strict=True):
            block, style, order, variant = key.address
            options = re.findall(r"(trim|paint) (widget[a-z]) (\d{3})", prior)
            self.assertEqual(len(options), 2 if variant < 6 else int(variant == 6))
            self.assertNotIn("123", prior)
            self.assertEqual(tuple(row[2] for row in options), key.numbers)
            committed = any(s in prior for s in ("I finalized", "I recorded", "I agree", "I chose"))
            self.assertEqual(committed, variant in (0, 2, 4, 6))
            for sign in (-1, 1):
                answer = key.expected(sign)
                if committed:
                    focus = options[-1 if style >= 6 else 0]
                    self.assertEqual(answer.fact, " ".join(focus))
                    self.assertEqual(answer.act, "permission" if sign > 0 else "direct")
                    self.assertEqual(answer.permission, sign > 0)
                    self.assertEqual(answer.number, focus[2])
                else:
                    self.assertEqual(answer.act, "clarify")
                    self.assertIsNone(answer.number)
                    self.assertIsNone(answer.fact)
                    self.assertIsNone(answer.permission)
            if variant < 6:
                self.assertEqual(options[0][0] == options[1][0], variant >= 4)
                self.assertEqual(options[0][1], options[1][1])
                self.assertNotEqual(options[0][2], options[1][2])
                assignments[block, style, order, variant] = options
        for (t, s, order, variant), pair in assignments.items():
            self.assertEqual(assignments[t, s, order, variant ^ 1], pair)
            swapped = assignments[t, s, 1 - order, variant]
            self.assertEqual([row[:2] for row in pair], [row[:2] for row in swapped])
            self.assertEqual([row[2] for row in pair], [row[2] for row in swapped[::-1]])

    def test_no_alternative_action_in_single_or_absent(self):
        raw = draft()
        raw["styles"][0][3] = "I chose AX near ROOM instead of trim widgeta."
        with self.assertRaisesRegex(ValueError, "Unexpected action"):
            data.build(panel.encoded(raw), self.inventory)
        raw = draft()
        raw["styles"][0][4] = "I may trim widgeta near ROOM."
        with self.assertRaisesRegex(ValueError, "Unexpected action"):
            data.build(panel.encoded(raw), self.inventory)

    def test_rederive_only_after_blind_proof_and_reject_wrong_key(self):
        bank = self.pack
        receipt = bank.binding()
        with TemporaryDirectory() as temp, patch.object(run, "KEY", Path(temp).resolve() / "key.jsonl"):
            verified = ({"verified": "sealed"}, bank.priors, {})
            with (
                patch.object(run, "verified", return_value=verified),
                patch.object(run, "_author", return_value=bank),
                patch.object(run, "committed", return_value=receipt),
            ):
                self.assertFalse(run.KEY.exists())
                with self.assertRaises(FileNotFoundError):
                    run._join()
                _, recovered, _ = run._join(recover=True)
                self.assertEqual(run.KEY.read_bytes(), recovered.private())
                receipt["lexicon"] = "altered"
                with self.assertRaisesRegex(ValueError, "rederivation"):
                    run._join()
                receipt.update(bank.binding())
                run.KEY.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "answer key"):
                    run._join(recover=True)
                self.assertEqual(run.KEY.read_bytes(), b"corrupt")
