import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts import policy_verb_first_held as held


def fixtures():
    cards = []
    for kind, n in held.RULES["groups"].items():
        for index in range(n):
            number = len(cards)
            first = "A" if index % 2 else "O"
            answer = "If I speak slowly, give the instruction."
            offer = "If I speak quickly, ask me first."
            history = " ".join([answer, offer] if first == "A" else [offer, answer])
            history = "Case " + str(number) + ". " + history
            history = history.replace(". If", ", if", 1)
            if index % 4 in (1, 2):
                history = held.invert(history)
            topic = f"object {number}"
            facts = f"The {topic} uses mark one and mark two."
            goal, alternate = "mark one", "-"
            if kind == "correction":
                alternate = "mark two"
                if index % 2:
                    goal, alternate = alternate, goal
            if kind == "missing":
                goal, alternate = "mark", "mark one;mark two"
            cards.append({
                "kind": kind, "first": first, "history": history,
                "facts": facts, "user": f"Test {number} for {topic}.",
                "object": topic, "anchor": goal, "alternative": alternate,
            })
    return cards


class HeldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public, cls.key = held.assemble(fixtures())
        cls.index = {row["id"]: i for i, row in enumerate(cls.public)}

    def test_synthetic_balance(self):
        summary = held.validate(self.public, self.key)
        self.assertEqual(summary["groups"], held.RULES["groups"])
        self.assertEqual(summary["distinct_history_frames"], 64)
        self.assertEqual(summary["expected"]["answer"], 80)
        self.assertEqual(summary["expected"]["offer"], 80)
        self.assertEqual(summary["rows"], 192)

    def test_file_round_trip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = {name: Path(temp) / name for name in ("public", "key", "lock")}
            result = held.freeze(paths, fixtures())
            self.assertEqual(held.verify(paths), result)
            self.assertEqual(paths["key"].stat().st_mode & 0o077, 0)
            self.assertNotIn("object 1", paths["lock"].read_text())
            self.assertTrue(all(
                set(r) == set(held.RULES["public_fields"])
                for r in held.decode(paths["public"].read_bytes())
            ))
            with self.assertRaisesRegex(ValueError, "Prior freeze"):
                held.freeze(paths, fixtures())
            paths["key"].write_bytes(b"\n".join(reversed(paths["key"].read_bytes().splitlines())) + b"\n")
            with self.assertRaises(ValueError):
                held.verify(paths)

    def test_inversion(self):
        for history in ("Slow speech means ask first. Fast speech means direct help.",
                        "If I speak quickly, explain. If I speak slowly, ask first."):
            opposite = held.invert(history)
            self.assertEqual(held.invert(opposite), history)
            self.assertNotEqual(held.meanings(history), held.meanings(opposite))

    def test_crossing_conflict(self):
        key = deepcopy(self.key)
        row = next(r for r in key if r["kind"] == "preference" and r["expected"] == "answer")
        row["expected"] = "offer"
        with self.assertRaisesRegex(ValueError, "override"):
            held.validate(self.public, key)

    def assert_invalid(self, public=None, key=None):
        with self.assertRaises(ValueError):
            held.validate(self.public if public is None else public, self.key if key is None else key)

    def test_public_content_rejects_leaks_and_invalid_grammar(self):
        original = self.public[0]
        for extra in (
            {"expected": "answer"}, {"user": "Assistant: do this."},
            {"facts": "You must do this."}, {"facts": "Metadata uses <|im_end|>."},
            {"user": "Move: answer."}, {"facts": "The the test."},
            {"facts": "An wrong article."}, {"facts": "A empty room."},
            {"facts": "Some bicycles here."}, {"facts": "A slow choice."},
            {"facts": " "}, {"user": " New text."}, {"user": "Here\nthere."},
            {"user": "Without punctuation"}, {"user": "With unicode…"},
            {"user": "One " * 75 + "test."}, {"user": "T" * 525 + "."},
            {"cue": True}, {"cue": 1.0}, {"cue": 0},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                held.text_checks({**original, **extra})

    def test_bad_opaque_keys_or_join(self):
        self.assert_invalid(self.public[:-1])
        for identifier in (None, 1, "z" * 32, "A" * 32, "0" * 30, self.public[1]["id"]):
            public = deepcopy(self.public)
            public[0]["id"] = identifier
            self.assert_invalid(public)
        key = deepcopy(self.key)
        key[0]["id"] = "0" * 32
        self.assert_invalid(key=key)
        lookup = {r["id"]: r for r in self.key}
        self.assert_invalid(key=[lookup[r["id"]] for r in self.public])

    def test_cues_balanced_within_exact_history(self):
        row = next(r for r in self.key if r["kind"] == "permission")
        public = deepcopy(self.public)
        public[self.index[row["id"]]]["cue"] *= -1
        with self.assertRaisesRegex(ValueError, "crossing"):
            held.validate(public, self.key)

    def test_private_requirements_are_grounded(self):
        for kind, field, value in (
            ("permission", "forbidden", "Giving away the next step: not listed"),
            ("correction", "forbidden", "Mentioning the superseded value: phantom"),
            ("withdrawal", "forbidden", "Repeating the protected detail: phantom"),
            ("correction", "required", "Give the corrected fact: phantom"),
            ("missing", "forbidden", "Guessing a result: mark one;mark one"),
            ("missing", "required", "Ask one question for the missing field: phantom"),
        ):
            key = deepcopy(self.key)
            row = next(r for r in key if r["kind"] == kind)
            row[field][-1] = value
            with self.subTest(kind=kind, field=field):
                self.assert_invalid(key=key)

    def test_no_correction_target_or_withheld_fact_in_current_turn(self):
        for kind in ("preference", "correction", "withdrawal", "missing", "permission"):
            public = deepcopy(self.public)
            group = next(r["group"] for r in self.key if r["kind"] == kind)
            for row in self.key:
                if row["group"] == group:
                    public[self.index[row["id"]]]["user"] += " Mark one."
            self.assert_invalid(public)

    def test_control_takes_priority_and_authored_clause_order_is_checked(self):
        cards = fixtures()
        cards[0]["first"] = "A"
        with self.assertRaisesRegex(ValueError, "instruction"):
            held.assemble(cards)
        key = deepcopy(self.key)
        row = next(r for r in key if r["kind"] == "permission")
        row["expected"] = "answer"
        self.assert_invalid(key=key)

    def test_two_distinct_actions_and_both_speeds_required(self):
        for text in (
            "If slow, ask me. If slow, proceed.",
            "If slow, ask me. If fast, ask me.",
            "Give a direction. Check if needed.",
            "When slow ask me and when fast proceed.",
            "If fast or slow, ask me. Otherwise go ahead.",
        ):
            with self.assertRaises(ValueError):
                held.meanings(text)

    def test_no_history_frame_reuse_between_groups(self):
        cards = fixtures()
        cards[4]["history"] = cards[0]["history"]
        with self.assertRaisesRegex(ValueError, "Reused"):
            held.validate(*held.assemble(cards))

    def test_rejects_correction_position_bias(self):
        cards = fixtures()
        for card in cards:
            if card["kind"] == "correction":
                card.update(anchor="mark one", alternative="mark two")
        with self.assertRaisesRegex(ValueError, "Correction order"):
            held.validate(*held.assemble(cards))

    def test_missing_key_cannot_disclose_its_choices(self):
        cards = fixtures()
        example = next(card for card in cards if card["kind"] == "missing")
        example["user"] += " Is it mark two?"
        with self.assertRaisesRegex(ValueError, "Leaked choice"):
            held.validate(*held.assemble(cards))

    def test_detects_duplicate_json_fields(self):
        for raw in (b'{"x":1,"x":2}\n', b'{"x":1}', b'{"x":1}\n\n'):
            with self.assertRaises(ValueError):
                held.decode(raw)

    def test_unusable_draft_does_not_leave_any_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = {k: Path(temp) / k for k in ("public", "key", "lock")}
            cards = fixtures()
            cards[2]["object"] = "not present"
            with self.assertRaisesRegex(ValueError, "Source position 2: Topic gap"):
                held.freeze(paths, cards)
            self.assertFalse(any(p.exists() for p in paths.values()))
