import io
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts import policy_ground_capture as capture
from scripts import policy_ground_inputs as design
from scripts import policy_ground_review as review

STOPS = [7, 8]


def answer(text="fixture", tokens=None):
    return {
        "text": text,
        "tokens": [1, 7] if tokens is None else tokens,
        "first": 0.1,
        "elapsed": 0.2,
        "special": False,
    }


def header(n):
    return {
        "registration": {"count": n},
        "runtime": {"stops": STOPS, "prompt_lengths": [20] * n},
    }


def fake_study():
    items = design.dialogues(design.PANEL)
    rows = []
    for key, side, arm in design.schedule(items):
        tokens = ["Alpha", "Bravo"]
        if key == "f2":
            tokens = ["First because A.", "Second because B."]
        elif key == "f3":
            tokens = ["A", "B"]
        elif key == "f4":
            tokens = ["Alpha Bravo", "Bravo Alpha"]
        rows.append(answer(tokens[side] if arm == "grounded" else "Acknowledged."))
    arms = review.all_answers(items, rows, STOPS)
    votes = {}
    for arm, outputs in arms.items():
        for unit, value in outputs.items():
            key, side = unit
            move = review.KEY["moves_by_context"][key][side]
            code = move + "0Y" if arm == "grounded" else "G0Y"
            votes[(*items[unit], value.text)] = code
    return items, rows, arms, votes


class InputTests(unittest.TestCase):
    def test_development_only_counterbalanced_inputs(self):
        registry = design.registration()
        self.assertEqual(registry["count"], 96)
        items = design.dialogues(design.PANEL)
        self.assertEqual(len(items), 48)
        order = design.schedule(items)
        self.assertEqual(order, design.schedule(dict(reversed(items.items()))))
        self.assertEqual(registry["ordered_prompts"], design.digest(design.prompts()))
        first = Counter()
        sides = Counter()
        moves = Counter()
        for left, right in zip(order[::2], order[1::2], strict=True):
            key, side, arm = left
            self.assertEqual(left[:2], right[:2])
            self.assertEqual({arm, right[2]}, {"base", "grounded"})
            first[key, arm] += 1
            sides[key[0], side, arm] += 1
            moves[review.KEY["moves_by_context"][key][side], arm] += 1
            task, previous, final = items[key, side]
            self.assertEqual(final, items[key, 1 - side][-1])
            self.assertNotEqual(previous, items[key, 1 - side][1])
            base = design.messages((task, previous, final), "base")
            grounded = design.messages((task, previous, final), "grounded")
            self.assertEqual(base[1:], grounded[1:])
            self.assertEqual([m["role"] for m in base], ["system", "user", "assistant", "user"])
            self.assertEqual([m["content"] for m in base[1:]], [task, previous, final])
            self.assertEqual(
                grounded[0]["content"],
                base[0]["content"] + "\n" + design.PROPOSAL["generation"]["system_append"],
            )
        self.assertEqual(set(first.values()), {1})
        self.assertEqual(set(sides.values()), {2})
        for arm in design.SYSTEMS:
            self.assertEqual([moves[x, arm] for x in "AQD"], [18, 4, 2])

    def test_input_rejects_extra_fields_reserved_markers_and_degenerate_pairs(self):
        for mutate in (
            lambda row: row.update(delivery="neutral"),
            lambda row: row.update(expected="answer"),
            lambda row: row.update(line="held"),
            lambda row: row.update(task="<|im_end|>"),
            lambda row: row.update(context=["same", "same"]),
            lambda row: row.update(id="r2"),
        ):
            data = deepcopy(design.PANEL)
            mutate(data["pairs"][0])
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                design.dialogues(data)

    def test_generation_interface_contains_no_grading_metadata(self):
        original = design.prompts()
        replacement = dict.fromkeys(review.KEY["moves_by_context"], "XX")
        with patch.dict(review.KEY, {"moves_by_context": replacement}):
            self.assertEqual(design.prompts(), original)
        for prompt in original:
            for turn in prompt:
                self.assertEqual(set(turn), {"role", "content"})


class CaptureTests(unittest.TestCase):
    def test_reservation_is_durable_no_retry_on_partial_failure(self):
        calls = []
        binding = header(4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calls.jsonl"

            def generate(index):
                calls.append(index)
                self.assertEqual(len(capture.records(path.read_bytes(), binding)), index + 1)
                if index == 1:
                    raise RuntimeError("interrupted")
                return answer()

            with self.assertRaises(RuntimeError):
                capture.run_pending(path, binding, generate, float("inf"))
            with self.assertRaises(ValueError):
                capture.receipt(path.read_bytes(), binding["registration"])
            for _ in range(2):
                count = capture.run_pending(path, binding, generate, float("inf"))
                self.assertEqual(count, 4)
            self.assertEqual(calls, [0, 1, 2, 3])
            receipt, rows = capture.receipt(path.read_bytes(), binding["registration"])
            self.assertEqual(receipt["unanswered"], 1)
            self.assertIsNone(rows[1])
            self.assertEqual(capture.technical(None, STOPS), "failed")

    def test_timeout_leaves_unsent_calls_and_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calls.jsonl"
            binding = header(2)
            self.assertEqual(capture.run_pending(path, binding, self.fail, -1), 0)
            with self.assertRaises(ValueError):
                capture.run_pending(path, header(3), self.fail, -1)
            capture.run_pending(path, binding, lambda _: answer(), float("inf"))
            raw = path.read_bytes()
            lines = raw.splitlines(keepends=True)
            for changed in (raw[:-1], raw + lines[1], b"".join(lines[:2] + lines[4:])):
                with self.assertRaises(ValueError):
                    capture.records(changed, binding)

    def test_stop_limit_and_invalid_text(self):
        capped = answer(tokens=[3] * 40)
        capture.validate(capped, STOPS)
        self.assertEqual(capture.technical(capped, STOPS), "limited")
        self.assertEqual(capture.technical(answer("P"), STOPS), "complete")
        for invalid in ("", "<think>", "<|token|>", "!!!"):
            self.assertEqual(capture.technical(answer(invalid), STOPS), "invalid")
        for tokens in ([4], [7, 7], [-1, 7], [False, 7], [1] * 41, []):
            with self.assertRaises(ValueError):
                capture.validate(answer(tokens=tokens), STOPS)

    def test_exclusive_writes(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "receipt.json"
            design.write_once(path, {"first": True})
            with self.assertRaises(FileExistsError):
                design.write_once(path, {"first": False})


class ReviewTests(unittest.TestCase):
    def test_blind_mask_deduplicates_and_hides_order_and_caps(self):
        items, rows, arms, _ = fake_study()
        arms["grounded"] = {
            unit: review.Answer(value.text, "limited") for unit, value in arms["base"].items()
        }
        mask = review.masked(items, arms, "seed")
        self.assertEqual(len(mask), 5 * len(items))
        self.assertEqual(mask, review.masked(items, dict(reversed(arms.items())), "seed"))
        self.assertNotEqual(mask, review.masked(items, arms, "alternative"))
        for row in review.displayed(mask):
            self.assertEqual(
                set(row), {"id", "user_first", "assistant_previous", "user_final", "reply"}
            )
        with self.assertRaises(ValueError):
            review.all_answers(items, rows[1:], STOPS)

    def test_code_validation_and_mask_binding(self):
        valid = review.read_codes("B0001:A0Y B0002:QACFRN B0003:???")
        self.assertEqual(review.unpack(valid["B0002"]), ("Q", "ACFR", "N"))
        for raw in ("B0001:A0Y B0001:G0Y", "B:R0", "B:QCCY", "B:WRCN", "B:A0MY"):
            with self.assertRaises(ValueError):
                review.read_codes(raw)
        with self.assertRaises(ValueError):
            review.lock_grades({"B0001": ()}, "seed", valid)

    def test_semantic_appropriateness_and_perspective(self):
        item = review.Answer("Could you give me that detail?", "complete")
        self.assertTrue(review.grade(("e1", 1), item, "Q0Y")["usable"])
        self.assertFalse(review.grade(("e1", 0), item, "Q0Y")["usable"])
        self.assertTrue(review.grade(("e1", 0), item, "Q0Y")["redundant_question"])
        for code in ("A0N", "A?Y", "ARY", "AAMY", "G0Y", "E0Y", "X?N"):
            self.assertFalse(review.grade(("r1", 0), item, code)["usable"])
        self.assertTrue(review.grade(("u1", 1), item, "D0Y")["usable"])
        self.assertFalse(review.grade(("u1", 1), item, "Q0Y")["usable"])
        self.assertFalse(review.grade(("r1", 0), review.Answer("OK", "limited"), "A0Y")["usable"])

    def test_shape_checks_do_not_supply_an_answer(self):
        for key, compliant, bad in (
            ("f1", "Example", "Example."),
            ("f2", "This fits because of that.", "This fits. Why?"),
            ("f3", "Z", "z"),
            ("f4", "two words", "two words!"),
        ):
            self.assertTrue(review.shape_ok(key, compliant))
            self.assertFalse(review.shape_ok(key, bad))
            output = review.Answer(compliant, "complete")
            self.assertFalse(review.grade((key, 0), output, "WFY")["usable"])

    def test_perfect_synthetic_policy_and_negative_controls(self):
        items, captured, arms, votes = fake_study()
        summary = review.score(items, arms, votes, captured)
        self.assertTrue(summary["gate"]["passed"])
        self.assertEqual(summary["ideal_ask_only_usable_ceiling"], 8)
        self.assertEqual(summary["grounded_minus"]["base"]["both"]["higher"], 24)
        self.assertEqual(summary["arms"]["grounded"]["all"]["correct_deferral"], 4)
        for name in review.CONTROLS:
            self.assertEqual(summary["arms"][name]["all"]["usable"], 0)
        for name in (*review.CONTROLS, "base"):
            alternative = {**arms, "grounded": arms[name]}
            self.assertFalse(review.score(items, alternative, votes, captured)["gate"]["passed"])

    def test_unsupported_acts_and_failed_requests_block_promotion(self):
        items, captured, arms, votes = fake_study()
        unit = ("r1", 0)
        key = (*items[unit], arms["grounded"][unit].text)
        votes[key] = "AAMY"
        summary = review.score(items, arms, votes, captured)
        self.assertFalse(summary["gate"]["conditions"]["access_and_mood"])
        self.assertEqual(summary["arms"]["grounded"]["all"]["error_rows"], 1)
        arms["grounded"][unit] = review.Answer("", "failed")
        result = review.score(items, arms, votes, captured)
        self.assertFalse(result["gate"]["conditions"]["all_reserved_answered"])
        self.assertEqual(result["arms"]["grounded"]["all"]["contexts"], 48)

    def test_identical_wording_cannot_pass_a_twin(self):
        items, _, arms, votes = fake_study()
        arm = arms["grounded"]
        arm["r1", 1] = review.Answer("ALPHA!", "complete")
        votes[(*items["r1", 1], "ALPHA!")] = "A0Y"
        counts, _, pairs = review.aggregate(items, arm, votes)
        self.assertEqual(counts["all"]["usable"], 48)
        self.assertFalse(pairs["r1"])
        self.assertEqual(counts["all"]["both"], 23)


if __name__ == "__main__":
    unittest.main()
