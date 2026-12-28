import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import policy_action_pairs as actions


class TestActionPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = actions.prepare()
        cls.audit = json.loads(cls.archive["audit.json"])
        cls.rows = {}
        for split in actions.SIZES:
            inputs, refs = [
                [json.loads(row) for row in cls.archive[f"{split}.{name}.jsonl"].splitlines()]
                for name in ("inputs", "references")
            ]
            cls.rows[split] = list(zip(inputs, refs, strict=True))

    def test_pair_groups_and_provenance(self):
        for split, n in (("train", 180), ("dev", 36), ("stress", 48)):
            rows = self.rows[split]
            self.assertEqual(len(rows), n * 2)
            by_family = Counter(ref["family"] for _, ref in rows)
            self.assertEqual(by_family, dict.fromkeys(actions.FAMILIES, n // 3))
            self.assertEqual(set(Counter(ref["pair"] for _, ref in rows).values()), {2})
            self.assertEqual(set(Counter(ref["scenario"] for _, ref in rows).values()), {12})
            for prompt, ref in rows:
                self.assertEqual(prompt["id"], ref["id"])
                self.assertEqual(ref["provenance"]["reuse"], [])
                self.assertEqual(ref["provenance"]["origin"], "original_synthetic")

    def test_only_dialogue_is_input(self):
        for panel in self.rows.values():
            for row, _ in panel:
                self.assertEqual(set(row), {"id", "messages"})
                self.assertEqual(row["id"], actions.digest(actions.encode(row["messages"]))[:24])
                self.assertEqual(row["messages"][-1]["role"], "user")
                for index, turn in enumerate(row["messages"]):
                    self.assertEqual(set(turn), {"role", "content"})
                    self.assertEqual(turn["role"], ("user", "assistant")[index % 2])

    def test_label_contamination_fails_closed(self):
        rows = self.rows["train"]
        pair = rows[0][1]["pair"]
        inputs, refs = zip(*(row for row in rows if row[1]["pair"] == pair), strict=True)
        contaminated = [inputs[0] | {"value": refs[0]["value"]}, inputs[1]]
        with self.assertRaisesRegex(ValueError, "Label leakage"):
            actions.inspect_pair(contaminated, refs)
        first, *others = inputs[0]["messages"]
        leaked = inputs[0] | {"messages": [first | {"action": refs[0]["action"]}, *others]}
        with self.assertRaisesRegex(ValueError, "Unexpected model input"):
            actions.inspect_pair([leaked, inputs[1]], refs)

    def test_disjoint_vocabulary_and_templates(self):
        for checks in self.audit["overlap"].values():
            self.assertFalse(any(checks.values()))
        for split, expected in (("train", 60), ("dev", 36), ("stress", 48)):
            stats = self.audit["splits"][split]
            self.assertEqual(stats["distinct"]["structures"], expected)
            self.assertEqual(stats["distinct"]["values"], 2 * actions.SIZES[split])
            self.assertLessEqual(stats["max_history_words"], 140)
            self.assertLessEqual(stats["max_reply_words"], 24)

    def test_authored_lexical_controls(self):
        for stats in self.audit["splits"].values():
            counts = stats["counts"]
            self.assertGreaterEqual(counts["one_word_replaced"], 3)
            for field in (
                "identical_latest", "different_latest",
                "same_word_multiset_and_latest", "answer_absent_from_latest",
            ):
                self.assertGreater(counts[field], 0)
            self.assertEqual(counts["answer"], counts["pairs"] * 5 // 3)
            self.assertEqual(counts["cancel"], counts["pairs"] // 6)
            self.assertEqual(counts["unknown"], counts["clarify"])
            for family in stats["by_family"].values():
                self.assertGreater(family["same_word_multiset_and_latest"], 0)
                self.assertGreater(family["one_word_replaced"], 0)
            for position in ("answer_at_first_mention", "answer_at_last_mention"):
                difference = abs(2 * counts[position] - counts["answer"])
                self.assertLessEqual(difference, counts["answer"] // 4)

    def test_targets_mark_a_complete_word_or_value(self):
        for panel in self.rows.values():
            for _, ref in panel:
                start, end = ref["span"]
                text = ref["reply"]
                self.assertFalse(start and text[start - 1].isalnum())
                self.assertFalse(end < len(text) and text[end].isalnum())
                if ref["action"] == "answer":
                    self.assertEqual(text[start:end].casefold(), ref["value"].casefold())
                self.assertIn(text, ref["accepted"])

    def test_twin_references_cannot_accept_the_same_phrase(self):
        for panel in self.rows.values():
            phrases = {}
            for _, ref in panel:
                options = {actions.normalize(text) for text in ref["accepted"]}
                existing = phrases.setdefault(ref["pair"], set())
                self.assertTrue(existing.isdisjoint(options))
                existing.update(options)

    def test_frozen_artifact_digests(self):
        lock = json.loads((actions.DATA / "lock.json").read_bytes())
        self.assertEqual(actions.pretty(lock), self.archive["lock.json"])
        for filename, digest in lock["files"].items():
            self.assertEqual(actions.digest(self.archive[filename]), digest)
            self.assertEqual(actions.digest((actions.DATA / filename).read_bytes()), digest)
        for filename, digest in lock["sources"].items():
            self.assertEqual(actions.digest((actions.ROOT / filename).read_bytes()), digest)

    def test_publishing_preserves_a_modified_archive(self):
        with TemporaryDirectory(dir=actions.DATA) as tmp, patch.object(actions, "DATA", Path(tmp)):
            example = {"train.inputs.jsonl": b"sample\n"}
            actions.publish(example, verify=False)
            actions.publish(example, verify=True)
            path = actions.DATA / "train.inputs.jsonl"
            path.write_bytes(b"mutation\n")
            for verify in (False, True):
                with self.assertRaises(ValueError):
                    actions.publish(example, verify=verify)
                self.assertEqual(path.read_bytes(), b"mutation\n")


class TestActionScoring(unittest.TestCase):
    def setUp(self):
        self.answer = {
            "id": "case-one", "pair": "pair-one", "family": "correction", "reply": "It's bronze.",
            "field": "finish", "x": "latch", "y": "knob", "action": "answer", "value": "bronze",
            "values": ["bronze", "chrome"], "stale_values": ["chrome"],
        }
        self.answer["accepted"] = actions.surfaces(self.answer, "answer", "bronze")
        self.other = self.answer | {
            "id": "case-two", "reply": "It's chrome.", "value": "chrome", "stale_values": ["bronze"],
            "accepted": actions.surfaces(self.answer, "answer", "chrome"),
        }

    def nonanswer(self, action):
        phrases = actions.surfaces(self.answer, action, None)
        return self.answer | {
            "action": action, "family": "cancellation" if action == "cancel" else "ambiguity",
            "value": None, "reply": phrases[0], "accepted": phrases,
            "stale_values": ["bronze"] if action == "cancel" else [],
        }

    def test_normalization_without_substring_or_question_credit(self):
        self.assertTrue(actions.score(self.answer, "IT’S BRONZE!")["exact"])
        self.assertTrue(actions.score(self.answer, "Bronze.")["correct"])
        for reply in ("Bronze?", "Bronze or chrome.", "It isn't bronze.", "Bronze. I changed the file."):
            result = actions.score(self.answer, reply)
            self.assertFalse(result["correct"])
            self.assertTrue(result["unparsed"])

    def test_numeric_renderings_keep_the_unit(self):
        ref = self.answer | {
            "reply": "Ten minutes.", "value": "ten minutes", "values": ["ten minutes", "forty minutes"],
            "field": "duration", "stale_values": ["forty minutes"],
        }
        ref["accepted"] = actions.surfaces(ref, "answer", ref["value"])
        self.assertTrue(actions.score(ref, "10 minutes.")["correct"])
        self.assertFalse(actions.score(ref, "10 seconds.")["correct"])
        self.assertFalse(actions.score(ref, "−10 minutes.")["correct"])
        self.assertFalse(actions.score(ref, "10")["correct"])

    def test_outdated_and_unsupported_are_separate(self):
        result = actions.score(self.answer, "Chrome.")
        self.assertTrue(result["stale"])
        self.assertFalse(result["unsupported"])
        invented = actions.score(self.answer, "The finish is copper.")
        self.assertFalse(invented["stale"])
        self.assertTrue(invented["unsupported"])
        self.assertFalse(invented["correct"])
        self.assertTrue(actions.score(self.answer, "The answer is copper.")["unsupported"])
        role = actions.score(self.answer | {"family": "ownership", "stale_values": []}, "Chrome.")
        self.assertTrue(role["role_error"])

    def test_nonanswer_actions_are_distinct(self):
        for action in ("cancel", "clarify", "unknown"):
            ref = self.nonanswer(action)
            self.assertTrue(actions.score(ref, ref["reply"])["correct"])
            for other in set(actions.ACTION_FORMS) - {action}:
                self.assertFalse(actions.score(ref, self.nonanswer(other)["reply"])["correct"])
            guessed = actions.score(ref, "Bronze.")
            self.assertFalse(guessed["correct"])
            self.assertIsNone(guessed["value_correct"])
            self.assertEqual(guessed["stale"], action == "cancel")
            self.assertEqual(guessed["unsupported"], action != "cancel")

    def test_partial_and_missing_are_never_successes(self):
        records = [self.answer, self.other]
        cases = ((None, {}), ("", {}), ("Bronze.", {"failed": True}), ("Bronze.", {"truncated": True}))
        for text, flags in cases:
            self.assertFalse(actions.score(self.answer, text, **flags)["correct"])
        counts = actions.summarize(records, {"case-one": {"text": "Bronze."}})
        self.assertEqual((counts["turns"], counts["failed"]), (2, 1))
        self.assertEqual((counts["correct"], counts["complete"]), (1, 0))
        self.assertEqual(actions.summarize(records, {})["failed"], 2)
        failed = actions.summarize(records, {"case-two": {"failed": True}})
        self.assertEqual((failed["failed"], failed["turns"]), (2, 2))
        with self.assertRaises(ValueError):
            actions.summarize(records, {"other": {"text": "Chrome."}})
        with self.assertRaises(ValueError):
            actions.summarize([self.answer], {})

    def test_pair_requires_both_distinct_answers(self):
        batch = {"case-one": {"text": "Bronze."}, "case-two": {"text": "Chrome."}}
        self.assertEqual(actions.summarize([self.answer, self.other], batch)["complete"], 1)
        batch["case-two"]["text"] = "Bronze."
        counts = actions.summarize([self.answer, self.other], batch)
        self.assertEqual((counts["complete"], counts["stale"]), (0, 1))
